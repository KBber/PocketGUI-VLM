#!/usr/bin/env python3
"""Offline & live Prefill latency / KV-prefix-cache / Token-budget ablation tool (P1).

Addresses the real-device finding that Prefill consumes 92.92% of inference latency
(single-step P50 = 13.74 s across 33 Xiaomi 13 calls).

Provides two rigorous experiments:
  1. Offline Token Budget & Target Element Retention Analysis (`500 / 350 / 250` tokens):
     Re-prunes real AndroidControl test screens + B04-v2 Chinese screens under each budget
     and measures estimated tokens (P50/P95/Max), retained node count, and exact
     Target Element Retention Rate (whether the ground-truth click/type control survives!).
  2. Multi-Step Session Prefill & KV-Prefix-Cache Ablation (`cache_prompt` off vs on
     × `500 / 350 / 250` budget × `stable_prefix` vs `unstable_prefix`):
     Replays realistic 5-step same-goal episodes against `llama-server` to measure
     `prompt_ms` P50/P90, `decode_ms` P50/P90, `wall_ms` P50/P90, Prefill share,
     KV-cache hit tokens (`cache_n`), and output consistency between `cache_prompt` on/off.

Supports `--offline-only` for pure static budget/retention analysis with zero LLM server.
"""

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import DEFAULT_BASE_URL, chat, health  # noqa: E402
from scripts.build_b04_planner_data import (  # noqa: E402
    extract_goal_from_user_prompt,
    parse_android_control_forest,
)
from scripts.exp_a11y_tree_planner import (  # noqa: E402
    IndexedElement,
    PLANNER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT_V1,
    build_action_grammar,
    build_planner_messages,
    estimate_tokens,
    parse_action,
    prune_ui_tree,
)
from eval.eval_b04_planner import parse_prompt_elements  # noqa: E402


DEFAULT_BUDGETS = (500, 350, 250)

# Compact system prompt (~70 est tokens) used when budget <= 280 so controls still fit within 250 tokens
PLANNER_SYSTEM_PROMPT_COMPACT = (
    '输出单步JSON:click(clk)|type(edt,不回车)|swipe_up|back|done。'
    '错页/空树/失败用back或swipe_up;确认达成再done。'
)


def _pct(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    if q == 0.5:
        return round(float(statistics.median(s)), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 1)


def _rebuild_prompt_under_budget(
    row: Dict[str, Any],
    budget: int,
    *,
    system_prompt: str,
    prefix_mode: str = "stable",
) -> Tuple[List[Dict[str, str]], List[IndexedElement], Optional[bool]]:
    """Re-budget a canonical eval sample under `budget` and check if ground-truth target survives."""
    user_text = row["messages"][1]["content"]
    lines = user_text.splitlines()
    goal = extract_goal_from_user_prompt(user_text)
    pkg = ""
    hist_line = "无"
    for ln in lines:
        if ln.startswith("包:"):
            pkg = ln[2:].strip()
        elif ln.startswith("历史:"):
            hist_line = ln[3:].strip()

    elems = parse_prompt_elements(user_text)
    # Assign deterministic synthetic spatial/priority ranks preserving top/bottom nav & editable
    # so `build_planner_messages` trims lower-priority mid-screen nodes first.
    n_el = len(elems)
    prioritized: List[IndexedElement] = []
    for i, el in enumerate(elems):
        is_edge = (i <= 1) or (i >= max(0, n_el - 2))
        if el.editable or (el.clickable and is_edge):
            prio = 0
        elif el.clickable:
            prio = 1
        elif is_edge:
            prio = 2
        else:
            prio = 3
        prioritized.append(
            IndexedElement(
                idx=el.idx,
                node=None,
                cls_short=el.cls_short,
                label=el.label,
                primary_label=el.primary_label,
                flags=el.flags,
                bounds=(0, i * 100, 1000, i * 100 + 80),
                clickable=el.clickable,
                editable=el.editable,
                priority=prio,
                pkg=pkg,
            )
        )

    history = [] if hist_line == "无" else [h.strip() for h in hist_line.split(";") if h.strip()]
    # Compact system prompt for both 350 and 250 token budgets so controls are not crowded out.
    eff_sys = PLANNER_SYSTEM_PROMPT_COMPACT if budget <= 360 else system_prompt
    if budget <= 280:
        history = history[-2:]
    elif budget <= 360:
        history = history[-3:]
    msgs, kept = build_planner_messages(
        goal, pkg, history, prioritized, max_prompt_tokens=budget, system_prompt=eff_sys
    )
    if prefix_mode == "unstable":
        # Simulate putting volatile history/pkg BEFORE static goal (breaks KV prefix reuse)
        u_lines = msgs[1]["content"].splitlines()
        goal_ln = next((l for l in u_lines if l.startswith("目标:")), f"目标:{goal}")
        pkg_ln = next((l for l in u_lines if l.startswith("包:")), f"包:{pkg}")
        hist_ln = next((l for l in u_lines if l.startswith("历史:")), f"历史:{hist_line}")
        rest = [l for l in u_lines if not l.startswith(("目标:", "包:", "历史:"))]
        msgs = [
            msgs[0],
            {"role": "user", "content": "\n".join([hist_ln, pkg_ln, goal_ln] + rest)},
        ]

    gold = json.loads(row["messages"][2]["content"])
    target_retained: Optional[bool] = None
    if gold.get("action") in ("click", "type") and isinstance(gold.get("id"), int):
        orig_id = gold["id"]
        if 0 <= orig_id < len(elems):
            orig_el = elems[orig_id]
            target_retained = any(
                k.label == orig_el.label and k.cls_short == orig_el.cls_short and k.flags == orig_el.flags
                for k in kept
            )
    return msgs, kept, target_retained


def run_offline_budget_retention_study(
    eval_rows: Sequence[Dict[str, Any]],
    *,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    system_prompt: str = PLANNER_SYSTEM_PROMPT,
    raw_parquet: Optional[Path] = None,
    raw_parquet_limit: int = 120,
) -> Dict[str, Any]:
    """Measure token distributions and Target Element Retention Rate across budgets."""
    eval_results: Dict[str, Any] = {}
    for b in budgets:
        est_toks: List[int] = []
        kept_counts: List[int] = []
        retained_flags: List[bool] = []
        retained_zh: List[bool] = []
        retained_en: List[bool] = []
        for r in eval_rows:
            msgs, kept, retained = _rebuild_prompt_under_budget(r, b, system_prompt=system_prompt)
            est_toks.append(estimate_tokens(msgs[0]["content"] + "\n" + msgs[1]["content"]))
            kept_counts.append(len(kept))
            if retained is not None:
                retained_flags.append(retained)
                lang = (r.get("meta") or {}).get("lang", "")
                if lang == "zh":
                    retained_zh.append(retained)
                elif lang == "en":
                    retained_en.append(retained)
        eval_results[str(b)] = {
            "budget": b,
            "prompt_variant": "compact" if b <= 360 else "full",
            "n": len(eval_rows),
            "est_tokens_p50": _pct([float(x) for x in est_toks], 0.5),
            "est_tokens_p95": _pct([float(x) for x in est_toks], 0.95),
            "est_tokens_max": max(est_toks) if est_toks else 0,
            "avg_kept_nodes": round(sum(kept_counts) / max(1, len(kept_counts)), 2),
            "target_eval_n": len(retained_flags),
            "target_retention_rate": round(sum(retained_flags) / max(1, len(retained_flags)), 4),
            "target_retention_en": round(sum(retained_en) / max(1, len(retained_en)), 4) if retained_en else None,
            "target_retention_zh": round(sum(retained_zh) / max(1, len(retained_zh)), 4) if retained_zh else None,
        }

    # Optional: also check retention on raw un-pruned AndroidControl test screens (real 50-300 node forests!)
    raw_ac_results: Optional[Dict[str, Any]] = None
    if raw_parquet is not None and raw_parquet.is_file():
        import pyarrow.parquet as pq

        tbl = pq.read_table(raw_parquet, columns=["messages"])
        msgs_col = tbl["messages"].to_pylist()
        parsed_raw: List[Tuple[str, str, List[IndexedElement], Tuple[int, int]]] = []
        for msgs in msgs_col:
            if len(parsed_raw) >= raw_parquet_limit:
                break
            rmap = {m["role"]: m["content"] for m in msgs if isinstance(m, dict)}
            raw_asst = str(rmap.get("assistant", "")).replace("!FUNCTIONCALL", "").strip()
            try:
                act = json.loads(raw_asst)
            except ValueError:
                continue
            if act.get("name") != "click":
                continue
            params = act.get("parameters") or {}
            x, y = params.get("x"), params.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                continue
            nodes, w, h, pkg = parse_android_control_forest(
                str(rmap.get("screen_description", "")),
                default_pkg=str(rmap.get("active_application", "")),
            )
            if not nodes:
                continue
            pruned = prune_ui_tree(nodes, w, h, max_nodes=48)
            # Only include screens where the click target exists in the 48-node pruned set
            if any(e.clickable and (e.bounds[0] - 10) <= x <= (e.bounds[2] + 10) and (e.bounds[1] - 10) <= y <= (e.bounds[3] + 10) for e in pruned):
                goal = " ".join(str(rmap.get("instruction", "")).split())
                parsed_raw.append((goal, pkg or "android", pruned, (int(x), int(y))))

        raw_ac_results = {}
        for b in budgets:
            eff_sys = PLANNER_SYSTEM_PROMPT_COMPACT if b <= 360 else system_prompt
            toks_b: List[int] = []
            nodes_b: List[int] = []
            hits = 0
            for goal, pkg, pruned, (tx, ty) in parsed_raw:
                msgs, kept = build_planner_messages(
                    goal, pkg, [], pruned, max_prompt_tokens=b, system_prompt=eff_sys
                )
                toks_b.append(estimate_tokens(msgs[0]["content"] + "\n" + msgs[1]["content"]))
                nodes_b.append(len(kept))
                if any(e.clickable and (e.bounds[0] - 10) <= tx <= (e.bounds[2] + 10) and (e.bounds[1] - 10) <= ty <= (e.bounds[3] + 10) for e in kept):
                    hits += 1
            raw_ac_results[str(b)] = {
                "budget": b,
                "n": len(parsed_raw),
                "est_tokens_p50": _pct([float(x) for x in toks_b], 0.5),
                "avg_kept_nodes": round(sum(nodes_b) / max(1, len(nodes_b)), 2),
                "target_retention_rate": round(hits / max(1, len(parsed_raw)), 4),
            }

    return {
        "eval_set_retention": eval_results,
        "raw_android_control_retention": raw_ac_results,
    }


def build_synthetic_multistep_sessions(eval_rows: Sequence[Dict[str, Any]], n_sessions: int = 4, steps_per_session: int = 5) -> List[List[Dict[str, Any]]]:
    """Create multi-step same-goal replay sessions to benchmark real KV-prefix caching."""
    sessions: List[List[Dict[str, Any]]] = []
    # Pick distinct rows with rich UI trees as templates and synthesize 5 progressive history steps per session
    rich_rows = [r for r in eval_rows if len(parse_prompt_elements(r["messages"][1]["content"])) >= 8]
    if not rich_rows:
        rich_rows = list(eval_rows)
    step_events = [
        [],
        ["1:click(2:搜索)->changed"],
        ["1:click(2:搜索)->changed", '2:type(1,"端侧模型")->changed'],
        ["1:click(2:搜索)->changed", '2:type(1,"端侧模型")->changed', "3:click(3:提交)->changed"],
        ["1:click(2:搜索)->changed", '2:type(1,"端侧模型")->changed', "3:click(3:提交)->changed", "4:swipe_up->changed"],
    ]
    for s_idx in range(min(n_sessions, len(rich_rows))):
        base_r = rich_rows[s_idx]
        base_goal = extract_goal_from_user_prompt(base_r["messages"][1]["content"])
        sess: List[Dict[str, Any]] = []
        for st in range(steps_per_session):
            src_r = rich_rows[(s_idx * steps_per_session + st) % len(rich_rows)]
            u_lines = src_r["messages"][1]["content"].splitlines()
            hist_str = "; ".join(step_events[st]) if step_events[st] else "无"
            new_u = []
            for ln in u_lines:
                if ln.startswith("目标:"):
                    new_u.append(f"目标:{base_goal}")
                elif ln.startswith("历史:"):
                    new_u.append(f"历史:{hist_str}")
                else:
                    new_u.append(ln)
            sess.append({
                "messages": [
                    dict(base_r["messages"][0]),
                    {"role": "user", "content": "\n".join(new_u)},
                    dict(src_r["messages"][2]),
                ],
                "meta": dict(src_r.get("meta") or {}),
            })
        sessions.append(sess)
    return sessions


def run_live_prefill_ablation(
    sessions: Sequence[Sequence[Dict[str, Any]]],
    *,
    base_url: str,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    system_prompt: str = PLANNER_SYSTEM_PROMPT_V1,
    max_tokens: int = 32,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Run live `cache_prompt` × `budget` × `prefix_mode` ablation on `llama-server`."""
    configs = []
    for b in budgets:
        configs.append((f"budget_{b}_cache_off_stable", b, False, "stable"))
        configs.append((f"budget_{b}_cache_on_stable", b, True, "stable"))
    # Add unstable prefix control at budget=500 to quantify stable-prefix gain directly
    configs.append(("budget_500_cache_on_unstable", 500, True, "unstable"))

    # Warmup 2 calls
    if sessions and sessions[0]:
        w_msgs, w_kept, _ = _rebuild_prompt_under_budget(sessions[0][0], 500, system_prompt=system_prompt)
        for _ in range(2):
            chat(
                messages=w_msgs,
                grammar=build_action_grammar(w_kept),
                max_tokens=16,
                temperature=0.0,
                cache_prompt=False,
                base_url=base_url,
                timeout=timeout,
            )

    results: Dict[str, Any] = {}
    outputs_by_cfg: Dict[str, List[str]] = {}

    for name, budget, cache_flag, prefix_mode in configs:
        wall_list: List[float] = []
        prompt_ms_list: List[float] = []
        decode_ms_list: List[float] = []
        prompt_n_list: List[int] = []
        cache_n_list: List[int] = []
        raw_outs: List[str] = []
        act_hits = 0
        retained_flags: List[bool] = []

        for sess in sessions:
            # Flush slot cache between sessions by running one dummy uncached boundary if needed
            for step_i, row in enumerate(sess):
                msgs, kept, retained = _rebuild_prompt_under_budget(
                    row, budget, system_prompt=system_prompt, prefix_mode=prefix_mode
                )
                if retained is not None:
                    retained_flags.append(retained)
                grammar = build_action_grammar(kept)
                gold_obj = json.loads(row["messages"][2]["content"])
                t0 = time.perf_counter()
                raw_out, timings, _ = chat(
                    messages=msgs,
                    grammar=grammar,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    cache_prompt=cache_flag,
                    base_url=base_url,
                    timeout=timeout,
                )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                wall_list.append(wall_ms)
                raw_outs.append(raw_out.strip())
                parsed = parse_action(raw_out, kept)
                if parsed["ok"] and isinstance(parsed["action"], dict):
                    if parsed["action"].get("action") == gold_obj.get("action"):
                        act_hits += 1
                if isinstance(timings.get("prompt_ms"), (int, float)):
                    prompt_ms_list.append(float(timings["prompt_ms"]))
                if isinstance(timings.get("predicted_ms"), (int, float)):
                    decode_ms_list.append(float(timings["predicted_ms"]))
                if isinstance(timings.get("prompt_n"), (int, float)):
                    prompt_n_list.append(int(timings["prompt_n"]))
                if isinstance(timings.get("cache_n"), (int, float)):
                    cache_n_list.append(int(timings["cache_n"]))

        outputs_by_cfg[name] = raw_outs
        total_p = sum(prompt_ms_list)
        total_d = sum(decode_ms_list)
        prefill_share = round(total_p / max(0.01, total_p + total_d), 4) if prompt_ms_list else None
        results[name] = {
            "budget": budget,
            "prompt_variant": "compact" if budget <= 360 else "full",
            "cache_prompt": cache_flag,
            "prefix_mode": prefix_mode,
            "calls": len(wall_list),
            "target_retention_rate": round(sum(retained_flags) / len(retained_flags), 4) if retained_flags else None,
            "action_accuracy": round(act_hits / max(1, len(wall_list)), 4),
            "prompt_n_mean": round(sum(prompt_n_list) / max(1, len(prompt_n_list)), 1) if prompt_n_list else None,
            "cache_n_mean": round(sum(cache_n_list) / max(1, len(cache_n_list)), 1) if cache_n_list else 0.0,
            "prompt_ms_p50": _pct(prompt_ms_list, 0.5),
            "prompt_ms_p90": _pct(prompt_ms_list, 0.9),
            "decode_ms_p50": _pct(decode_ms_list, 0.5),
            "wall_ms_p50": _pct(wall_list, 0.5),
            "wall_ms_p90": _pct(wall_list, 0.9),
            "prefill_share": prefill_share,
        }

    # Check output agreement and relative prefill speedup between cache_off and cache_on
    agreement: Dict[str, float] = {}
    cache_speedup: Dict[str, Optional[float]] = {}
    for b in budgets:
        off_outs = outputs_by_cfg.get(f"budget_{b}_cache_off_stable", [])
        on_outs = outputs_by_cfg.get(f"budget_{b}_cache_on_stable", [])
        if off_outs and len(off_outs) == len(on_outs):
            same = sum(1 for a, c in zip(off_outs, on_outs) if a == c)
            agreement[f"budget_{b}_cache_on_vs_off_agreement"] = round(same / len(off_outs), 4)
        p_off = results.get(f"budget_{b}_cache_off_stable", {}).get("prompt_ms_p50")
        p_on = results.get(f"budget_{b}_cache_on_stable", {}).get("prompt_ms_p50")
        cache_speedup[f"budget_{b}_prefill_speedup_x"] = round(p_off / p_on, 2) if (p_off and p_on and p_on > 0) else None

    return {
        "relative_speed_note": "Colab GPU latency is for relative ablation comparison only; never replaces on-device Xiaomi 13 latency acceptance.",
        "configs": results,
        "cache_output_agreement": agreement,
        "cache_prefill_speedup": cache_speedup,
    }


def verify_adb_forwarded_phone(
    base_url: str,
    *,
    platform: str = sys.platform,
    adb_fn: Optional[Callable[..., bytes]] = None,
    tasklist_fn: Optional[Callable[[], str]] = None,
) -> Dict[str, Any]:
    """Confirm `base_url` is an ADB-forwarded Android phone server, never a local Windows llama-server."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if host not in ("127.0.0.1", "localhost") or port is None:
        raise SystemExit(f"--adb-forwarded-phone requires loopback URL with port, got: {base_url}")

    if platform == "win32":
        if tasklist_fn is None:
            out = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
            ).stdout
        else:
            out = tasklist_fn()
        if "llama-server.exe" in (out or "").lower():
            raise SystemExit(
                "Local Windows llama-server.exe is running; refusing --adb-forwarded-phone to prevent local inference."
            )

    if adb_fn is None:
        import ui_tree
        adb_fn = ui_tree.adb
    forwards = adb_fn("forward", "--list", timeout=5).decode("utf-8", "replace")
    fwd_re = re.compile(rf"^\s*(\S+)\s+tcp:{port}\s+tcp:\d+", re.MULTILINE)
    m_fwd = fwd_re.search(forwards)
    if not m_fwd:
        raise SystemExit(
            f"No ADB TCP forward found for tcp:{port}. Start phone server with scripts/start_phone_server.py first."
        )
    phone_pid = adb_fn("shell", "pidof", "llama-server", timeout=5).decode("utf-8", "replace").strip()
    if not re.search(r"\b\d+\b", phone_pid):
        raise SystemExit("Phone has no running llama-server process (pidof llama-server is empty).")
    return {"serial": m_fwd.group(1), "port": port, "phone_llama_pid": int(phone_pid.split()[0])}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-jsonl", type=Path, default=ROOT / "data" / "b04_planner_val.jsonl")
    p.add_argument("--raw-parquet", type=Path, default=ROOT / "data" / "raw_android_control" / "test-00000-of-00001.parquet")
    p.add_argument("--raw-parquet-limit", type=int, default=120)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--prompt-mode", choices=("v1", "v2"), default="v1")
    p.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS),
                   help="Token budgets to run in live ablation (default: 500 350 250)")
    p.add_argument("--sessions", type=int, default=4)
    p.add_argument("--steps-per-session", type=int, default=5)
    p.add_argument("--offline-only", action="store_true", help="Only run static token budget & target retention study")
    p.add_argument("--adb-forwarded-phone", action="store_true",
                   help="Allow loopback URL on Windows ONLY after verifying ADB forward + phone llama-server + zero local llama-server.exe")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    eval_rows = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    sys_prompt = PLANNER_SYSTEM_PROMPT_V1 if args.prompt_mode == "v1" else PLANNER_SYSTEM_PROMPT

    offline = run_offline_budget_retention_study(
        eval_rows,
        budgets=DEFAULT_BUDGETS,
        system_prompt=sys_prompt,
        raw_parquet=args.raw_parquet if args.raw_parquet.is_file() else None,
        raw_parquet_limit=args.raw_parquet_limit,
    )
    report: Dict[str, Any] = {
        "prompt_mode": args.prompt_mode,
        "budgets": list(args.budgets),
        "offline_budget_retention": offline,
        "live_prefill_ablation": None,
    }

    if not args.offline_only:
        if sys.platform == "win32" and ("127.0.0.1" in args.base_url or "localhost" in args.base_url):
            if not args.adb_forwarded_phone:
                raise SystemExit(
                    "Local Windows live Prefill ablation is strictly forbidden. "
                    "Run live ablation on Colab L4, pass --adb-forwarded-phone for an ADB-forwarded phone server, or pass --offline-only."
                )
            report["phone_forward_verified"] = verify_adb_forwarded_phone(args.base_url)
        ok, msg = health(args.base_url)
        if not ok:
            raise SystemExit(f"llama-server unavailable at {args.base_url}: {msg}")
        sessions = build_synthetic_multistep_sessions(
            eval_rows, n_sessions=args.sessions, steps_per_session=args.steps_per_session
        )
        report["live_prefill_ablation"] = run_live_prefill_ablation(
            sessions,
            base_url=args.base_url,
            budgets=tuple(args.budgets),
            system_prompt=sys_prompt,
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
