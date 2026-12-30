#!/usr/bin/env python3
"""Independent offline generalization benchmark for B04-Planner GGUF models (P1).

Evaluates a local/remote `llama-server` planner model against a zero-leakage,
template-family-disjoint validation/test JSONL, reporting:
  - Action Accuracy (5-way action type accuracy)
  - Target Accuracy (ID accuracy on click/type ground-truth steps)
  - Exact Action Match (action + ID + normalized type text)
  - False Done Rate (overall non-done samples + 5 anti-premature-done buckets)
  - Done Recall / Precision and False Back Rate (a planner that never says `done` has 0 false done)
  - Home False Back Rate (`back` predicted on a launcher screen, where it does nothing)
  - Error Diagnosis (wrong action / target / text / parse error, by language and tree size)
  - Recovery Accuracy (stall / error / wrong-app / empty-tree recovery cases)
  - ID Perturbation Stress Test (before vs after random UI-tree row shuffling & ID remapping)
  - Layout-Only Majority Baseline (ignores text, goal, package, and history)

Never relies solely on token_acc. Supports `--dry-run` for offline baseline & self-check, and
`--rescore PREDS.jsonl` to score archived predictions without a model.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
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
    canonical_raw_episode_id,
    extract_goal_from_user_prompt,
    extract_layout_signature,
    norm_text,
    verify_gates,
)
from scripts.exp_a11y_tree_planner import (  # noqa: E402
    IndexedElement,
    PROMPT_MODES,
    build_action_grammar,
    is_home_package,
    parse_action,
    resolve_system_prompt,
)

# These use each row's own system prompt instead of overriding it.
ROW_PROMPT_MODES = ("auto", "native")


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


def is_home_sample(row: Dict[str, Any]) -> bool:
    """Launcher screen, judged by the package line of the prompt so any dataset version works."""
    for ln in str(row["messages"][1]["content"]).splitlines():
        if ln.startswith("包:"):
            return is_home_package(ln[2:].strip())
        if ln == "控件:":
            break
    return False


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

    done_gold = n - len(non_done_recs)
    done_hit = sum(1 for r in records if r["gold_action"] == "done" and r["pred_action"] == "done")
    done_pred = done_hit + false_done

    non_back_recs = [r for r in records if r["gold_action"] != "back"]
    false_back = sum(1 for r in non_back_recs if r["pred_action"] == "back")

    home_recs = [r for r in non_back_recs if r.get("home_screen")]
    home_false_back = sum(1 for r in home_recs if r["pred_action"] == "back")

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
        "done_gold_n": done_gold,
        "done_pred_n": done_pred,
        "done_recall": round(done_hit / done_gold, 4) if done_gold else None,
        "done_precision": round(done_hit / done_pred, 4) if done_pred else None,
        "false_back_count": false_back,
        "false_back_denom": len(non_back_recs),
        "false_back_rate": round(false_back / len(non_back_recs), 4) if non_back_recs else None,
        "home_false_back_count": home_false_back,
        "home_false_back_denom": len(home_recs),
        "home_false_back_rate": round(home_false_back / len(home_recs), 4) if home_recs else None,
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


ERROR_KINDS = ("wrong_action", "wrong_target", "wrong_text", "parse_error")
# Upper bound (inclusive) of each bucket: controls shown to the planner after pruning.
TREE_SIZE_BUCKETS = ((0, "0"), (8, "1-8"), (16, "9-16"), (24, "17-24"))
_TREE_SIZE_ORDER = (*(name for _, name in TREE_SIZE_BUCKETS), "25+", "unknown")


def tree_size_bucket(size: Any) -> str:
    if type(size) is not int or size < 0:
        return "unknown"
    return next((name for top, name in TREE_SIZE_BUCKETS if size <= top), "25+")


def classify_error(rec: Dict[str, Any]) -> Optional[str]:
    """First thing that went wrong in one prediction, or None when it is an exact match."""
    if rec["exact_ok"]:
        return None
    if not rec["parse_ok"]:
        return "parse_error"
    if not rec["action_ok"]:
        return "wrong_action"
    return "wrong_text" if rec["target_ok"] else "wrong_target"


def _error_block(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    swaps: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for r in records:
        kind = classify_error(r)
        if kind is None:
            continue
        counts[kind] += 1
        if kind == "wrong_action":
            swaps[f"{r['gold_action']}->{r['pred_action']}"] += 1
        elif kind == "parse_error":
            # Separates bad model output from failed requests such as `URLError`.
            reasons[str(r.get("error") or "unknown").split("(")[0][:48]] += 1
    n, misses = len(records), sum(counts.values())
    return {
        "n": n,
        "misses": misses,
        "miss_rate": round(misses / n, 4) if n else None,
        **{kind: counts[kind] for kind in ERROR_KINDS},
        "wrong_action_pairs": dict(swaps.most_common()),
        "parse_error_reasons": dict(reasons.most_common()),
    }


def diagnose_errors(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Break misses down by cause: overall, per language, and by tree size.

    Each miss has exactly one cause, so the four causes always add up to `misses`. Records
    without `tree_size` (written before it was logged) fall in the `unknown` bucket.
    """
    def by_size(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[tree_size_bucket(r.get("tree_size"))].append(r)
        return {name: _error_block(groups[name]) for name in _TREE_SIZE_ORDER if name in groups}

    langs = {"en": [], "zh": []}  # type: Dict[str, List[Dict[str, Any]]]
    for r in records:
        langs.setdefault(r.get("lang") or "unknown", []).append(r)
    return {
        "overall": _error_block(records),
        "by_lang": {
            lang: {**_error_block(rows), "by_tree_size": by_size(rows)} for lang, rows in langs.items()
        },
        "by_tree_size": by_size(records),
    }


def summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "overall": compute_metrics(records),
        "en": compute_metrics([x for x in records if x["lang"] == "en"]),
        "zh": compute_metrics([x for x in records if x["lang"] == "zh"]),
        # Real-device rows get their own line: the overall score is mostly synthetic and AndroidControl.
        "by_source": {
            src: compute_metrics([x for x in records if x.get("source") == src])
            for src in sorted({x["source"] for x in records if x.get("source")})
        },
        "error_diagnosis": diagnose_errors(records),
    }


def _row_facts(row: Dict[str, Any]) -> Dict[str, Any]:
    """Record fields that follow from the eval row alone, for records written before they existed."""
    return {
        "tree_size": len(parse_prompt_elements(row["messages"][1]["content"])),
        "home_screen": is_home_sample(row),
        "source": str((row.get("meta") or {}).get("source", "")),
    }


def rescore_predictions(
    records: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]] = (),
    split: str = "clean",
) -> Dict[str, Any]:
    """Score saved predictions offline. `eval_rows` supplies tree size and home flag missing from old records."""
    known = {_sample_id(split, i, row): _row_facts(row) for i, row in enumerate(eval_rows, 1)}
    filled = [
        {"tree_size": None, **r, **{
            k: v for k, v in known.get(r.get("sample_id"), {}).items() if r.get(k) is None}}
        for r in records
    ]
    return {
        "n": len(filled),
        "matched_eval_rows": sum(1 for r in filled if r.get("sample_id") in known),
        "model_tags": sorted({str(r.get("model_tag") or "") for r in filled}),
        "config_fingerprints": sorted({str(r.get("config_fingerprint") or "") for r in filled}),
        "model": summarize_records(filled),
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
            "home_screen": is_home_sample(r),
        })

    return {
        "overall": compute_metrics(recs),
        "en": compute_metrics([x for x in recs if x["lang"] == "en"]),
        "zh": compute_metrics([x for x in recs if x["lang"] == "zh"]),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_id(split: str, idx: int, row: Dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    ep = str(meta.get("episode_id", ""))
    step = str(meta.get("step_id", ""))
    raw = f"{split}|{idx}|{ep}|{step}|{row['messages'][1]['content']}|{row['messages'][2]['content']}"
    return f"{split}_{idx:04d}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:10]}"


def build_inference_fingerprint(
    *,
    data_sha256: str,
    model_tag: str,
    model_sha256: str,
    prompt_mode: str,
    use_grammar: bool,
    cache_prompt: bool,
    temperature: float,
    max_tokens: int,
    system_prompt_sha256: str,
    split: str,
) -> Tuple[Dict[str, Any], str]:
    """Return canonical inference config dict and deterministic SHA-256 fingerprint."""
    cfg = {
        "split": split,
        "prompt_mode": prompt_mode,
        "use_grammar": bool(use_grammar),
        "cache_prompt": bool(cache_prompt),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "system_prompt_sha256": system_prompt_sha256,
    }
    payload = json.dumps(
        {
            "data_sha256": data_sha256,
            "model_tag": model_tag,
            "model_sha256": model_sha256,
            "inference_config": cfg,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return cfg, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit_val_against_v1_train(
    v1_train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Check B04-v2 validation set for cross-overlap against legacy B04-v1 training set."""
    tr_raw_eps = {
        canonical_raw_episode_id((r.get("meta") or {}).get("raw_episode_id") or (r.get("meta") or {}).get("episode_id", ""))
        for r in v1_train_rows
    }
    tr_goals = {norm_text(extract_goal_from_user_prompt(r["messages"][1]["content"])) for r in v1_train_rows}
    tr_prompts = {norm_text(r["messages"][1]["content"]) for r in v1_train_rows}

    exact_goal_indices: List[int] = []
    raw_ep_indices: List[int] = []
    prompt_indices: List[int] = []
    for idx, r in enumerate(val_rows, 1):
        meta = r.get("meta") or {}
        raw_ep = canonical_raw_episode_id(meta.get("raw_episode_id") or meta.get("episode_id", ""))
        if raw_ep and raw_ep in tr_raw_eps:
            raw_ep_indices.append(idx)
        if norm_text(extract_goal_from_user_prompt(r["messages"][1]["content"])) in tr_goals:
            exact_goal_indices.append(idx)
        if norm_text(r["messages"][1]["content"]) in tr_prompts:
            prompt_indices.append(idx)

    gate_audit = verify_gates(
        v1_train_rows,
        val_rows,
        min_train=max(1, len(v1_train_rows)),
        max_train=max(1, len(v1_train_rows)),
        expected_val=len(val_rows),
    )
    return {
        "v1_train_n": len(v1_train_rows),
        "val_n": len(val_rows),
        "raw_episode_overlap": len(raw_ep_indices),
        "prompt_overlap": len(prompt_indices),
        "template_family_overlap": gate_audit["template_family_overlap"],
        "goal_exact_overlap": len(exact_goal_indices),
        "goal_exact_val_indices": exact_goal_indices,
        "goal_near_dup_overlap": gate_audit["goal_near_dup_overlap"],
        "near_dup_examples": gate_audit["near_dup_examples"][:5],
        "fair_comparison_clean_eps_and_prompts": (
            len(raw_ep_indices) == 0 and len(prompt_indices) == 0 and gate_audit["template_family_overlap"] == 0
        ),
    }


def evaluate_model_on_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    base_url: str,
    prompt_mode: str = "v1",
    use_grammar: bool = True,
    cache_prompt: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 48,
    timeout: float = 60.0,
    checkpoint_jsonl: Optional[Path] = None,
    data_sha256: str = "",
    model_tag: str = "",
    model_sha256: str = "",
    split: str = "clean",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run live inference against `llama-server` on `rows` with config-verified per-step JSONL resume.

    Refuses to reuse cached predictions whenever data_sha256, model_sha256, model_tag,
    or inference_config changes.
    """
    sys_override = None if prompt_mode in ROW_PROMPT_MODES else resolve_system_prompt(prompt_mode)
    sys_ref = sys_override if sys_override is not None else (rows[0]["messages"][0]["content"] if rows else "")
    sys_sha = hashlib.sha256(sys_ref.encode("utf-8")).hexdigest()
    inf_cfg, cfg_fp = build_inference_fingerprint(
        data_sha256=data_sha256,
        model_tag=model_tag,
        model_sha256=model_sha256,
        prompt_mode=prompt_mode,
        use_grammar=use_grammar,
        cache_prompt=cache_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt_sha256=sys_sha,
        split=split,
    )

    recs: List[Dict[str, Any]] = []
    done_by_sid: Dict[str, Dict[str, Any]] = {}
    if checkpoint_jsonl is not None and checkpoint_jsonl.is_file():
        for ln_no, ln in enumerate(checkpoint_jsonl.read_text(encoding="utf-8").splitlines(), 1):
            if not ln.strip():
                continue
            item = json.loads(ln)
            rec_fp = item.get("config_fingerprint")
            if rec_fp != cfg_fp:
                raise ValueError(
                    f"Checkpoint config mismatch in {checkpoint_jsonl} line {ln_no}: "
                    f"cached config_fingerprint={rec_fp!r} != current {cfg_fp!r} "
                    "(refusing to reuse stale predictions across changed data/model/inference config)."
                )
            sid = item.get("sample_id")
            if isinstance(sid, str) and sid:
                done_by_sid[sid] = item
        if done_by_sid:
            print(f"  [Resume] Verified & loaded {len(done_by_sid)} cached records from {checkpoint_jsonl.name}", flush=True)
    if checkpoint_jsonl is not None:
        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)

    for idx, r in enumerate(rows, 1):
        sid = _sample_id(split, idx, r)
        if sid in done_by_sid:
            recs.append({**_row_facts(r), **done_by_sid[sid]})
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
                temperature=temperature,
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
            "sample_id": sid,
            "data_sha256": data_sha256,
            "model_tag": model_tag,
            "model_sha256": model_sha256,
            "inference_config": inf_cfg,
            "config_fingerprint": cfg_fp,
            "episode_id": meta.get("episode_id", ""),
            "template_family": meta.get("template_family", ""),
            "scenario": meta.get("scenario", ""),
            "lang": meta.get("lang", ""),
            "tree_size": len(elems),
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
            "home_screen": is_home_sample(r),
            "source": str(meta.get("source", "")),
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

    return summarize_records(recs), recs


def build_v1_vs_v2_compare_markdown(rep_a: Dict[str, Any], rep_b: Dict[str, Any]) -> str:
    """Strictly verify identical evaluation protocol and format fair B04-v1 vs B04-v2 Markdown report."""
    for key in ("eval_data_sha256", "eval_n", "perturb_n", "use_grammar"):
        if rep_a.get(key) != rep_b.get(key):
            raise ValueError(
                f"Unfair comparison refused: {key} differs ({rep_a.get(key)!r} vs {rep_b.get(key)!r}). "
                "Never splice partial historical runs; re-evaluate both models on identical dataset & protocol."
            )
    ma = (rep_a.get("model") or {}).get("overall") or {}
    mb = (rep_b.get("model") or {}).get("overall") or {}
    ena = (rep_a.get("model") or {}).get("en") or {}
    enb = (rep_b.get("model") or {}).get("en") or {}
    zha = (rep_a.get("model") or {}).get("zh") or {}
    zhb = (rep_b.get("model") or {}).get("zh") or {}
    pa = rep_a.get("id_perturbation") or {}
    pb = rep_b.get("id_perturbation") or {}

    def _pct_s(v: Optional[float]) -> str:
        return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "—"

    def _pp_s(v: Optional[float]) -> str:
        return f"{v * 100:+.2f} pp" if isinstance(v, (int, float)) else "—"

    tag_a = rep_a.get("model_tag") or "B04-v1"
    tag_b = rep_b.get("model_tag") or "B04-v2"
    def _row(name: str, key: str) -> str:
        a, b = ma.get(key), mb.get(key)
        # Reports written before this metric existed have no value, which is not the same as 0.
        diff = b - a if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        return f"| {name} | {_pct_s(a)} | {_pct_s(b)} | {_pp_s(diff)} |"

    drop_b = abs(min(0.0, float((pb.get("delta") or {}).get("exact_action_match") or 0.0)))
    targets = [
        ("Action Accuracy >= 80%", (mb.get("action_accuracy") or 0.0) >= 0.80),
        ("Target Accuracy >= 75%", (mb.get("target_accuracy") or 0.0) >= 0.75),
        ("Exact Action Match >= 70%", (mb.get("exact_action_match") or 0.0) >= 0.70),
        ("False Done Rate <= 3%", mb.get("false_done_rate") is not None and mb["false_done_rate"] <= 0.03),
        ("ID Perturbation Drop <= 10pp", drop_b <= 0.10),
    ]

    lines = [
        f"# B04-v1 vs B04-v2 公平离线泛化对照报告（n={rep_a.get('eval_n')}, perturb={rep_a.get('perturb_n')}）",
        "",
        f"- 统一验证集 SHA-256: `{rep_a.get('eval_data_sha256')}` | GBNF: `{rep_a.get('use_grammar')}` | `temperature=0.0`",
        "",
        f"| 指标 | {tag_a} | {tag_b} | 变化 (v2 - v1) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Action Accuracy | {_pct_s(ma.get('action_accuracy'))} | {_pct_s(mb.get('action_accuracy'))} | {_pp_s((mb.get('action_accuracy') or 0) - (ma.get('action_accuracy') or 0))} |",
        f"| Target Accuracy | {_pct_s(ma.get('target_accuracy'))} | {_pct_s(mb.get('target_accuracy'))} | {_pp_s((mb.get('target_accuracy') or 0) - (ma.get('target_accuracy') or 0))} |",
        f"| Exact Action Match | {_pct_s(ma.get('exact_action_match'))} | {_pct_s(mb.get('exact_action_match'))} | {_pp_s((mb.get('exact_action_match') or 0) - (ma.get('exact_action_match') or 0))} |",
        f"| False Done Rate | {_pct_s(ma.get('false_done_rate'))} | {_pct_s(mb.get('false_done_rate'))} | {_pp_s((mb.get('false_done_rate') or 0) - (ma.get('false_done_rate') or 0))} |",
        _row(f"Done Recall (n={mb.get('done_gold_n', ma.get('done_gold_n', '?'))})", "done_recall"),
        _row("Done Precision", "done_precision"),
        _row("False Back Rate", "false_back_rate"),
        _row("Home False Back Rate", "home_false_back_rate"),
        f"| Recovery Accuracy (Exact) | {_pct_s(ma.get('recovery_exact_acc'))} | {_pct_s(mb.get('recovery_exact_acc'))} | {_pp_s((mb.get('recovery_exact_acc') or 0) - (ma.get('recovery_exact_acc') or 0))} |",
        f"| EN Exact Match (n={enb.get('n')}) | {_pct_s(ena.get('exact_action_match'))} | {_pct_s(enb.get('exact_action_match'))} | {_pp_s((enb.get('exact_action_match') or 0) - (ena.get('exact_action_match') or 0))} |",
        f"| ZH Exact Match (n={zhb.get('n')}) | {_pct_s(zha.get('exact_action_match'))} | {_pct_s(zhb.get('exact_action_match'))} | {_pp_s((zhb.get('exact_action_match') or 0) - (zha.get('exact_action_match') or 0))} |",
        f"| ID 扰动前 Exact (n={pb.get('n')}) | {_pct_s((pa.get('before') or {}).get('exact_action_match'))} | {_pct_s((pb.get('before') or {}).get('exact_action_match'))} | — |",
        f"| ID 扰动后 Exact (n={pb.get('n')}) | {_pct_s((pa.get('after') or {}).get('exact_action_match'))} | {_pct_s((pb.get('after') or {}).get('exact_action_match'))} | — |",
        f"| ID 扰动变化 ΔExact | {_pp_s((pa.get('delta') or {}).get('exact_action_match'))} | {_pp_s((pb.get('delta') or {}).get('exact_action_match'))} | — |",
        "",
        "## 5 类禁止提前 `done` 失败切片",
        "",
        f"| 切片 | {tag_a} False Done / Exact | {tag_b} False Done / Exact |",
        "| :--- | :---: | :---: |",
    ]
    bda = ma.get("no_premature_done_breakdown") or {}
    bdb = mb.get("no_premature_done_breakdown") or {}
    for kind in NO_PREMATURE_DONE_KINDS:
        sa, sb = bda.get(kind) or {}, bdb.get(kind) or {}
        lines.append(
            f"| `{kind}` (n={sb.get('n', sa.get('n', 0))}) | "
            f"{_pct_s(sa.get('false_done_rate'))} / {_pct_s(sa.get('exact_match_rate'))} | "
            f"{_pct_s(sb.get('false_done_rate'))} / {_pct_s(sb.get('exact_match_rate'))} |"
        )
    lines.extend(["", "## 阶段目标核验（" + tag_b + "）"])
    for label, ok_flag in targets:
        lines.append(f"- {'PASS' if ok_flag else 'FAIL'}: {label}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-jsonl", type=Path, default=ROOT / "data" / "b04_planner_train.jsonl")
    p.add_argument("--eval-jsonl", type=Path, default=ROOT / "data" / "b04_planner_val.jsonl")
    p.add_argument("--v1-train-jsonl", type=Path,
                   default=ROOT / "eval_logs" / "v1_data_backup" / "planner_train_v1.jsonl",
                   help="Optional legacy B04-v1 train JSONL for cross-leakage fairness audit")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model-tag", default="", help="Model identifier (e.g. planner-v1-3b / planner-v2-3b)")
    p.add_argument("--model-sha256", default="", help="SHA-256 of the evaluated GGUF weights")
    p.add_argument("--model-path", type=Path, default=None, help="Optional GGUF path to hash for metadata only (never loaded)")
    p.add_argument("--prompt-mode", choices=(*ROW_PROMPT_MODES, *PROMPT_MODES), default="v2",
                   help="System prompt the model was trained with: v1, v2, or compact for v3. "
                        "'auto' (or 'native') uses the prompt stored in each eval row")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on eval samples (0 = all)")
    p.add_argument("--perturb-limit", type=int, default=120, help="Number of samples for ID perturbation stress test")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--no-grammar", action="store_true")
    p.add_argument("--cache-prompt", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Run offline layout-only baseline, cross-audit & perturbation check without LLM")
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for config-verified per-step JSONL resume checkpoints")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("V1_JSON", "V2_JSON"),
                   help="Fairly compare two completed JSON reports (refuses mismatched datasets/protocols)")
    p.add_argument("--rescore", type=Path, metavar="PREDS_JSONL",
                   help="Score saved clean predictions offline (no model). Uses --eval-jsonl for tree sizes if it exists")
    p.add_argument("--compare-out", type=Path, default=None, help="Optional Markdown output path for --compare")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    if args.compare:
        rep_a = json.loads(args.compare[0].read_text(encoding="utf-8"))
        rep_b = json.loads(args.compare[1].read_text(encoding="utf-8"))
        md = build_v1_vs_v2_compare_markdown(rep_a, rep_b)
        print(md)
        if args.compare_out is not None:
            args.compare_out.parent.mkdir(parents=True, exist_ok=True)
            args.compare_out.write_text(md, encoding="utf-8")
        return 0

    if args.rescore:
        def _read(path: Path) -> List[Dict[str, Any]]:
            return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        result = rescore_predictions(
            _read(args.rescore), _read(args.eval_jsonl) if args.eval_jsonl.is_file() else ())
        text = json.dumps(result, indent=2, ensure_ascii=False)
        print(text)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        return 0

    if not args.dry_run and sys.platform == "win32" and ("127.0.0.1" in args.base_url or "localhost" in args.base_url):
        raise SystemExit(
            ""
            ""
            "Run live evaluation on Colab L4 only, or pass --dry-run / --compare for offline checks."
        )

    eval_data_sha256 = _sha256_file(args.eval_jsonl)
    model_sha256 = args.model_sha256.strip()
    if not model_sha256 and args.model_path is not None and args.model_path.is_file():
        model_sha256 = _sha256_file(args.model_path)

    train_rows = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit and args.limit > 0:
        eval_rows = eval_rows[: args.limit]

    # Scoring a v3 dataset with the default v2 prompt would quietly understate the model.
    dataset_modes = sorted({
        next((m for m, text in PROMPT_MODES.items() if text == r["messages"][0]["content"]), "unknown")
        for r in eval_rows
    })
    if args.prompt_mode not in ROW_PROMPT_MODES and dataset_modes != [args.prompt_mode]:
        print(f"WARNING: --prompt-mode {args.prompt_mode} overrides the dataset's own prompt "
              f"({', '.join(dataset_modes)}). Use 'auto' to keep it.", file=sys.stderr)

    v1_cross_audit = None
    if args.v1_train_jsonl is not None and args.v1_train_jsonl.is_file():
        v1_rows = [json.loads(l) for l in args.v1_train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        v1_cross_audit = audit_val_against_v1_train(v1_rows, eval_rows)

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
        "eval_data_sha256": eval_data_sha256,
        "model_tag": args.model_tag,
        "model_sha256": model_sha256,
        "eval_n": len(eval_rows),
        "perturb_n": len(perturbed_rows),
        "prompt_mode": args.prompt_mode,
        "dataset_prompt_modes": dataset_modes,
        "use_grammar": not args.no_grammar,
        "cache_prompt": args.cache_prompt,
        "temperature": 0.0,
        "v1_train_cross_audit": v1_cross_audit,
        "layout_only_baseline": layout_baseline,
        "layout_only_baseline_perturbed": layout_baseline_perturbed["overall"],
    }

    if not args.dry_run:
        ok, msg = health(args.base_url)
        if not ok:
            raise SystemExit(f"llama-server unavailable at {args.base_url}: {msg}")

        clean_ckpt = (args.checkpoint_dir / "clean_preds.jsonl") if args.checkpoint_dir else None
        pert_ckpt = (args.checkpoint_dir / "perturbed_preds.jsonl") if args.checkpoint_dir else None

        print(f"[Eval 1/2] Evaluating {args.model_tag or 'model'} on {len(eval_rows)} clean samples (prompt_mode={args.prompt_mode})...", flush=True)
        model_summary, model_recs = evaluate_model_on_rows(
            eval_rows,
            base_url=args.base_url,
            prompt_mode=args.prompt_mode,
            use_grammar=not args.no_grammar,
            cache_prompt=args.cache_prompt,
            checkpoint_jsonl=clean_ckpt,
            data_sha256=eval_data_sha256,
            model_tag=args.model_tag,
            model_sha256=model_sha256,
            split="clean",
        )

        # Match original subset indices for exact apples-to-apples ID perturbation comparison
        orig_id_set = {id(r) for r in orig_for_perturb}
        orig_sub_recs = [rec for r, rec in zip(eval_rows, model_recs) if id(r) in orig_id_set]
        orig_sub_metrics = compute_metrics(orig_sub_recs)

        print(f"[Eval 2/2] Evaluating {args.model_tag or 'model'} on {len(perturbed_rows)} ID-perturbed samples...", flush=True)
        pert_summary, pert_recs = evaluate_model_on_rows(
            perturbed_rows,
            base_url=args.base_url,
            prompt_mode=args.prompt_mode,
            use_grammar=not args.no_grammar,
            cache_prompt=args.cache_prompt,
            checkpoint_jsonl=pert_ckpt,
            data_sha256=eval_data_sha256,
            model_tag=args.model_tag,
            model_sha256=model_sha256,
            split="perturbed",
        )
        pert_metrics = pert_summary["overall"]

        report["model"] = model_summary
        if v1_cross_audit and v1_cross_audit.get("goal_exact_val_indices"):
            excl = set(v1_cross_audit["goal_exact_val_indices"])
            report["model_excluding_v1_exact_goals"] = compute_metrics([r for r in model_recs if r["idx"] not in excl])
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
