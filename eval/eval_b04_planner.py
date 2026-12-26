#!/usr/bin/env python3
"""Independent offline generalization benchmark for B04-Planner GGUF models (P1).

Evaluates a local/remote `llama-server` planner model against a zero-leakage,
template-family-disjoint validation/test JSONL, reporting:
  - Action Accuracy (5-way action type accuracy)
  - Target Accuracy (ID accuracy on click/type ground-truth steps)
  - Exact Action Match (action + ID + normalized type text)
  - False Done Rate (overall non-done samples + 5 anti-premature-done buckets)
  - Recovery Accuracy (stall / error / wrong-app / empty-tree recovery cases)
  - ID Perturbation Stress Test (before vs after random UI-tree row shuffling & ID remapping)
  - Layout-Only Majority Baseline (ignores text, goal, package, and history)

Never relies solely on token_acc. Supports `--dry-run` for offline baseline & self-check.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import DEFAULT_BASE_URL, chat, health  # noqa: E402
from scripts.build_b04_planner_data import (  # noqa: E402
    NO_PREMATURE_DONE_KINDS,
    extract_layout_signature,
    norm_text,
)
from scripts.exp_a11y_tree_planner import (  # noqa: E402
    IndexedElement,
    PLANNER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT_V1,
    build_action_grammar,
    parse_action,
)


_RE_CTRL_LINE = re.compile(r"^\[(\d+)\]\s+(.*)\|([^|]+)\|([^|]+)$")


def parse_prompt_elements(user_text: str) -> List[IndexedElement]:
    """Reconstruct coordinate-free `IndexedElement` list from a canonical user prompt."""
    elems: List[IndexedElement] = []
    in_ctrl = False
    for ln in str(user_text or "").splitlines():
        if ln == "控件:":
            in_ctrl = True
            continue
        if ln == "动作:":
            break
        if not in_ctrl:
            continue
        m = _RE_CTRL_LINE.match(ln.strip())
        if not m:
            continue
        idx = int(m.group(1))
        label = m.group(2)
        cls_short = m.group(3)
        flags = tuple(f for f in m.group(4).split(",") if f)
        elems.append(
            IndexedElement(
                idx=idx,
                node=None,
                cls_short=cls_short,
                label=label,
                primary_label=label,
                flags=flags,
                bounds=(0, 0, 1, 1),
                clickable=("clk" in flags),
                editable=("edt" in flags),
            )
        )
    return elems


def perturb_sample_ids(row: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], bool]:
    """Randomly permute UI control rows and remap `[0..K-1]` IDs & ground-truth action ID.

    Preserves goal, package, history, and all control texts/classes/flags verbatim.
    Returns `(perturbed_row, was_perturbed)` where `was_perturbed` is True if >=2 rows shuffled.
    """
    user_text = row["messages"][1]["content"]
    lines = user_text.splitlines()
    try:
        c_start = lines.index("控件:") + 1
        c_end = lines.index("动作:")
    except ValueError:
        return dict(row), False

    ctrl_lines = lines[c_start:c_end]
    parsed_ctrls: List[Tuple[int, str]] = []
    for cl in ctrl_lines:
        m = _RE_CTRL_LINE.match(cl.strip())
        if m:
            parsed_ctrls.append((int(m.group(1)), cl.split("] ", 1)[1]))

    if len(parsed_ctrls) < 2:
        return dict(row), False

    rng = random.Random(seed)
    order = list(range(len(parsed_ctrls)))
    # Ensure a genuine permutation (not identity) when >=2 elements exist
    for _ in range(8):
        rng.shuffle(order)
        if order != list(range(len(parsed_ctrls))):
            break
    if order == list(range(len(parsed_ctrls))):
        order[0], order[1] = order[1], order[0]

    old_to_new: Dict[int, int] = {}
    new_ctrl_lines: List[str] = []
    for new_idx, pos in enumerate(order):
        old_idx, body = parsed_ctrls[pos]
        old_to_new[old_idx] = new_idx
        new_ctrl_lines.append(f"[{new_idx}] {body}")

    new_user = "\n".join(lines[:c_start] + new_ctrl_lines + lines[c_end:])
    gold_obj = json.loads(row["messages"][2]["content"])
    new_gold = dict(gold_obj)
    if new_gold.get("action") in ("click", "type") and isinstance(new_gold.get("id"), int):
        if new_gold["id"] not in old_to_new:
            return dict(row), False
        new_gold["id"] = old_to_new[new_gold["id"]]

    new_row = {
        "messages": [
            dict(row["messages"][0]),
            {"role": "user", "content": new_user},
            {"role": "assistant", "content": json.dumps(new_gold, ensure_ascii=False, separators=(",", ":"))},
        ],
        "meta": dict(row["meta"], id_perturbed=True),
    }
    return new_row, True


def _is_exact_match(pred: Optional[Dict[str, Any]], gold: Dict[str, Any]) -> bool:
    if not isinstance(pred, dict):
        return False
    if pred.get("action") != gold.get("action"):
        return False
    act = gold.get("action")
    if act == "click":
        return pred.get("id") == gold.get("id")
    if act == "type":
        return (
            pred.get("id") == gold.get("id")
            and norm_text(str(pred.get("text", ""))) == norm_text(str(gold.get("text", "")))
        )
    if act in ("swipe_up", "back", "done"):
        return True
    return False


def _is_target_match(pred: Optional[Dict[str, Any]], gold: Dict[str, Any]) -> bool:
    if not isinstance(pred, dict):
        return False
    return pred.get("action") == gold.get("action") and pred.get("id") == gold.get("id")


def compute_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute comprehensive generalization metrics from per-sample prediction records."""
    n = len(records)
    if n == 0:
        return {"n": 0}

    act_ok = sum(1 for r in records if r["action_ok"])
    exact_ok = sum(1 for r in records if r["exact_ok"])
    parse_ok = sum(1 for r in records if r["parse_ok"])

    target_recs = [r for r in records if r["gold_action"] in ("click", "type")]
    target_ok = sum(1 for r in target_recs if r["target_ok"])

    non_done_recs = [r for r in records if r["gold_action"] != "done"]
    false_done = sum(1 for r in non_done_recs if r["pred_action"] == "done")

    nd_recs = [r for r in records if r.get("no_premature_done")]
    nd_false_done = sum(1 for r in nd_recs if r["pred_action"] == "done")
    nd_by_kind: Dict[str, Dict[str, Any]] = {}
    for kind in NO_PREMATURE_DONE_KINDS:
        sub = [r for r in nd_recs if r.get("no_done_kind") == kind]
        if sub:
            fd = sum(1 for r in sub if r["pred_action"] == "done")
            ex = sum(1 for r in sub if r["exact_ok"])
            nd_by_kind[kind] = {
                "n": len(sub),
                "false_done": fd,
                "false_done_rate": round(fd / len(sub), 4),
                "exact_match_rate": round(ex / len(sub), 4),
            }

    recov_recs = [r for r in records if r.get("recovery_case")]
    recov_ok = sum(1 for r in recov_recs if r["exact_ok"])
    recov_act_ok = sum(1 for r in recov_recs if r["action_ok"])

    wall_ms = [r["wall_ms"] for r in records if isinstance(r.get("wall_ms"), (int, float))]
    prompt_ms = [r["prompt_ms"] for r in records if isinstance(r.get("prompt_ms"), (int, float))]

    def _p(vals: List[float], q: float) -> Optional[float]:
        if not vals:
            return None
        s = sorted(vals)
        if q == 0.5:
            return round(float(statistics.median(s)), 1)
        idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
        return round(float(s[idx]), 1)

    return {
        "n": n,
        "parse_ok_rate": round(parse_ok / n, 4),
        "action_accuracy": round(act_ok / n, 4),
        "target_accuracy": round(target_ok / len(target_recs), 4) if target_recs else None,
        "target_n": len(target_recs),
        "exact_action_match": round(exact_ok / n, 4),
        "false_done_count": false_done,
        "false_done_denom": len(non_done_recs),
        "false_done_rate": round(false_done / len(non_done_recs), 4) if non_done_recs else 0.0,
        "no_premature_done_n": len(nd_recs),
        "no_premature_done_false_done": nd_false_done,
        "no_premature_done_false_done_rate": round(nd_false_done / len(nd_recs), 4) if nd_recs else None,
        "no_premature_done_breakdown": nd_by_kind,
        "recovery_n": len(recov_recs),
        "recovery_action_acc": round(recov_act_ok / len(recov_recs), 4) if recov_recs else None,
        "recovery_exact_acc": round(recov_ok / len(recov_recs), 4) if recov_recs else None,
        "wall_ms_p50": _p(wall_ms, 0.5),
        "wall_ms_p90": _p(wall_ms, 0.9),
        "prompt_ms_p50": _p(prompt_ms, 0.5),
    }


def run_layout_only_baseline(
    train_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Fit layout-only `(cls, flags)` majority lookup on train and score on eval_rows."""
    by_sig: Dict[Tuple[Tuple[str, str], ...], Counter[str]] = defaultdict(Counter)
    global_c: Counter[str] = Counter()

    for r in train_rows:
        sig = extract_layout_signature(r["messages"][1]["content"])
        ans = r["messages"][2]["content"]
        by_sig[sig][ans] += 1
        global_c[ans] += 1

    maj = {k: v.most_common(1)[0][0] for k, v in by_sig.items()}
    default_ans = global_c.most_common(1)[0][0] if global_c else '{"action":"click","id":0}'

    recs: List[Dict[str, Any]] = []
    for r in eval_rows:
        sig = extract_layout_signature(r["messages"][1]["content"])
        pred_raw = maj.get(sig, default_ans)
        pred_obj = json.loads(pred_raw)
        gold_obj = json.loads(r["messages"][2]["content"])
        meta = r.get("meta") or {}
        recs.append({
            "lang": meta.get("lang", ""),
            "gold_action": gold_obj.get("action"),
            "pred_action": pred_obj.get("action"),
            "parse_ok": True,
            "action_ok": pred_obj.get("action") == gold_obj.get("action"),
            "target_ok": _is_target_match(pred_obj, gold_obj),
            "exact_ok": _is_exact_match(pred_obj, gold_obj),
            "no_premature_done": bool(meta.get("no_premature_done")),
            "no_done_kind": str(meta.get("no_done_kind", "")),
            "recovery_case": bool(meta.get("recovery_case")),
        })

    return {
        "overall": compute_metrics(recs),
        "en": compute_metrics([x for x in recs if x["lang"] == "en"]),
        "zh": compute_metrics([x for x in recs if x["lang"] == "zh"]),
    }


def evaluate_model_on_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    base_url: str,
    prompt_mode: str = "v1",
    use_grammar: bool = True,
    cache_prompt: bool = False,
    max_tokens: int = 48,
    timeout: float = 60.0,
    checkpoint_jsonl: Optional[Path] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run live inference against `llama-server` on `rows` with optional per-step JSONL resume."""
    recs: List[Dict[str, Any]] = []
    done_by_idx: Dict[int, Dict[str, Any]] = {}
    if checkpoint_jsonl is not None and checkpoint_jsonl.is_file():
        for ln in checkpoint_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            item = json.loads(ln)
            if isinstance(item.get("idx"), int):
                done_by_idx[item["idx"]] = item
        if done_by_idx:
            print(f"  [Resume] Loaded {len(done_by_idx)} cached records from {checkpoint_jsonl.name}", flush=True)
    if checkpoint_jsonl is not None:
        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)

    sys_override = PLANNER_SYSTEM_PROMPT_V1 if prompt_mode == "v1" else (
        PLANNER_SYSTEM_PROMPT if prompt_mode == "v2" else None
    )

    for idx, r in enumerate(rows, 1):
        if idx in done_by_idx:
            recs.append(done_by_idx[idx])
            continue
        sys_msg = sys_override if sys_override is not None else r["messages"][0]["content"]
        user_msg = r["messages"][1]["content"]
        gold_obj = json.loads(r["messages"][2]["content"])
        meta = r.get("meta") or {}
        elems = parse_prompt_elements(user_msg)
        grammar = build_action_grammar(elems) if use_grammar else None

        t0 = time.perf_counter()
        raw_out = ""
        timings: Dict[str, Any] = {}
        err_str = ""
        try:
            raw_out, timings, _ = chat(
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                grammar=grammar,
                max_tokens=max_tokens,
                temperature=0.0,
                cache_prompt=cache_prompt,
                base_url=base_url,
                timeout=timeout,
            )
        except Exception as exc:
            err_str = f"{type(exc).__name__}:{exc}"
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        parsed = (
            {"ok": False, "action": None, "error": err_str}
            if err_str
            else parse_action(raw_out, elems)
        )
        pred_obj = parsed["action"] if parsed["ok"] else None

        recs.append({
            "idx": idx,
            "episode_id": meta.get("episode_id", ""),
            "template_family": meta.get("template_family", ""),
            "scenario": meta.get("scenario", ""),
            "lang": meta.get("lang", ""),
            "gold_action": gold_obj.get("action"),
            "gold": gold_obj,
            "pred_action": pred_obj.get("action") if isinstance(pred_obj, dict) else None,
            "pred": pred_obj,
            "raw_output": raw_out,
            "parse_ok": bool(parsed["ok"]),
            "error": err_str or ("" if parsed["ok"] else str(parsed.get("error", ""))),
            "action_ok": bool(isinstance(pred_obj, dict) and pred_obj.get("action") == gold_obj.get("action")),
            "target_ok": _is_target_match(pred_obj, gold_obj),
            "exact_ok": _is_exact_match(pred_obj, gold_obj),
            "no_premature_done": bool(meta.get("no_premature_done")),
            "no_done_kind": str(meta.get("no_done_kind", "")),
            "recovery_case": bool(meta.get("recovery_case")),
            "wall_ms": wall_ms,
            "prompt_ms": round(float(timings["prompt_ms"]), 1) if isinstance(timings.get("prompt_ms"), (int, float)) else None,
            "decode_ms": round(float(timings["predicted_ms"]), 1) if isinstance(timings.get("predicted_ms"), (int, float)) else None,
            "prompt_n": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"),
        })
        if checkpoint_jsonl is not None:
            with checkpoint_jsonl.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(recs[-1], ensure_ascii=False) + "\n")
        if idx % 25 == 0 or idx == len(rows):
            cur = compute_metrics(recs)
            print(
                f"  [{idx:3d}/{len(rows)}] act={cur['action_accuracy']:.3f} "
                f"tgt={cur['target_accuracy']} exact={cur['exact_action_match']:.3f} "
                f"false_done={cur['false_done_rate']:.3f} p50={cur['wall_ms_p50']}ms",
                flush=True,
            )

    summary = {
        "overall": compute_metrics(recs),
        "en": compute_metrics([x for x in recs if x["lang"] == "en"]),
        "zh": compute_metrics([x for x in recs if x["lang"] == "zh"]),
    }
    return summary, recs


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-jsonl", type=Path, default=ROOT / "data" / "b04_planner_train.jsonl")
    p.add_argument("--eval-jsonl", type=Path, default=ROOT / "data" / "b04_planner_val.jsonl")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--prompt-mode", choices=("native", "v1", "v2"), default="v1",
                   help="System prompt mode: 'v1' matches B04-v1 weights, 'native' uses file's prompt")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on eval samples (0 = all)")
    p.add_argument("--perturb-limit", type=int, default=120, help="Number of samples for ID perturbation stress test")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--no-grammar", action="store_true")
    p.add_argument("--cache-prompt", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Run offline layout-only baseline and perturbation check without LLM")
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional directory for per-step JSONL resume checkpoints")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    train_rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit and args.limit > 0:
        eval_rows = eval_rows[: args.limit]

    # Build ID-perturbed subset (select samples with >=2 controls so permutation is non-trivial)
    orig_for_perturb: List[Dict[str, Any]] = []
    perturbed_rows: List[Dict[str, Any]] = []
    for i, r in enumerate(eval_rows):
        if len(perturbed_rows) >= args.perturb_limit:
            break
        pr, ok = perturb_sample_ids(r, seed=args.seed + i * 31)
        if ok:
            orig_for_perturb.append(r)
            perturbed_rows.append(pr)

    layout_baseline = run_layout_only_baseline(train_rows, eval_rows)
    layout_baseline_perturbed = run_layout_only_baseline(train_rows, perturbed_rows)

    report: Dict[str, Any] = {
        "eval_jsonl": str(args.eval_jsonl.name),
        "eval_n": len(eval_rows),
        "perturb_n": len(perturbed_rows),
        "prompt_mode": args.prompt_mode,
        "use_grammar": not args.no_grammar,
        "cache_prompt": args.cache_prompt,
        "layout_only_baseline": layout_baseline,
        "layout_only_baseline_perturbed": layout_baseline_perturbed["overall"],
    }

    if not args.dry_run:
        ok, msg = health(args.base_url)
        if not ok:
            raise SystemExit(f"llama-server unavailable at {args.base_url}: {msg}")

        clean_ckpt = (args.checkpoint_dir / "clean_preds.jsonl") if args.checkpoint_dir else None
        pert_ckpt = (args.checkpoint_dir / "perturbed_preds.jsonl") if args.checkpoint_dir else None

        print(f"[Eval 1/2] Evaluating model on {len(eval_rows)} clean samples (prompt_mode={args.prompt_mode})...", flush=True)
        model_summary, model_recs = evaluate_model_on_rows(
            eval_rows,
            base_url=args.base_url,
            prompt_mode=args.prompt_mode,
            use_grammar=not args.no_grammar,
            cache_prompt=args.cache_prompt,
            checkpoint_jsonl=clean_ckpt,
        )

        # Match original subset indices for exact apples-to-apples ID perturbation comparison
        orig_id_set = {id(r) for r in orig_for_perturb}
        orig_sub_recs = [rec for r, rec in zip(eval_rows, model_recs) if id(r) in orig_id_set]
        orig_sub_metrics = compute_metrics(orig_sub_recs)

        print(f"[Eval 2/2] Evaluating model on {len(perturbed_rows)} ID-perturbed samples...", flush=True)
        pert_summary, pert_recs = evaluate_model_on_rows(
            perturbed_rows,
            base_url=args.base_url,
            prompt_mode=args.prompt_mode,
            use_grammar=not args.no_grammar,
            cache_prompt=args.cache_prompt,
            checkpoint_jsonl=pert_ckpt,
        )
        pert_metrics = pert_summary["overall"]

        report["model"] = model_summary
        report["id_perturbation"] = {
            "n": len(perturbed_rows),
            "before": {
                "action_accuracy": orig_sub_metrics["action_accuracy"],
                "target_accuracy": orig_sub_metrics["target_accuracy"],
                "exact_action_match": orig_sub_metrics["exact_action_match"],
            },
            "after": {
                "action_accuracy": pert_metrics["action_accuracy"],
                "target_accuracy": pert_metrics["target_accuracy"],
                "exact_action_match": pert_metrics["exact_action_match"],
            },
            "delta": {
                "action_accuracy": round(pert_metrics["action_accuracy"] - orig_sub_metrics["action_accuracy"], 4),
                "target_accuracy": (
                    round(pert_metrics["target_accuracy"] - orig_sub_metrics["target_accuracy"], 4)
                    if (pert_metrics["target_accuracy"] is not None and orig_sub_metrics["target_accuracy"] is not None)
                    else None
                ),
                "exact_action_match": round(pert_metrics["exact_action_match"] - orig_sub_metrics["exact_action_match"], 4),
            },
        }
        report["predictions_sample"] = model_recs[:20]

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact stdout summary
    stdout_summary = {k: v for k, v in report.items() if k != "predictions_sample"}
    print(json.dumps(stdout_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
