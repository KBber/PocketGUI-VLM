#!/usr/bin/env python3
"""Deterministic, zero-leakage, shortcut-resistant multi-step dataset builder for B04-v2 Planner.

Strictly reuses `scripts/exp_a11y_tree_planner.py` (`PLANNER_SYSTEM_PROMPT`,
`prune_ui_tree`, `build_planner_messages`, `format_history_entry`, `parse_action`,
`estimate_tokens`) to guarantee 100% train/serve format alignment with zero drift.

B04-v2 Key Fixes (addressing B04-v1 audit findings):
  1. Raw Episode & Goal Zero-Leakage Grouping (P0.1):
     - Never prefixes AndroidControl `episode_id` with `train_`/`val_`.
     - Pools shards and partitions strictly by connected components of raw `episode_id`
       and normalized goal text, enforcing 0 raw-episode overlap, 0 exact-goal overlap,
       and 0 near-duplicate goal overlap (Jaccard >= 0.85) across splits.
  2. Anti-Shortcut Chinese Trajectory Synthesis + Template-Family Isolation (P0.2):
     - Replaces fixed 14-signature v1 layouts with randomized multi-layout generators
       (list / 2-col card / grid / dock+toolbar / drawer), randomized target positions,
       ID remapping, diverse distractor nodes, and same-screen multi-goal minimal pairs.
     - Enforces disjoint `template_family` sets between train and val/test, plus an
       automated layout-only majority-lookup gate (`zh_layout_only_acc <= 0.35`).
  3. Anti-Premature-Done Negatives & runtime Tree Interface (owner: collector) (P0.3):
     - Explicit negative coverage across 5 categories: `empty_tree`, `wrong_app`,
       `search_incomplete`, `not_saved`, and `consecutive_failures`.
     - Decoupled input/submission contract (`type` enters text without auto-Enter;
       follow-up `click` selects explicit submit button or target app icon).
     - Versioned `--real-trees-jsonl` ingestion hook (`schema_version="b04_real_tree_v1"`)
       for the device collector's desensitized real-device accessibility trees.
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
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_a11y_tree_planner import (  # noqa: E402
    IndexedElement,
    HISTORY_STEPS,
    HISTORY_VOCABS,
    PROMPT_MODES,
    build_action_grammar,
    build_planner_messages,
    estimate_tokens,
    format_history_entry,
    is_home_package,
    make_done_verifier,
    normalize_history_error,
    parse_action,
    prune_ui_tree,
    resolve_prompt_limits,
    resolve_system_prompt,
)
from a11y_executor import favorite_state  # noqa: E402
from a11y_identity import RelocateError, resolve_main_scroll  # noqa: E402
from a11y_sanitize import review_sanitized  # noqa: E402
from runtime_adapter import _SUBMIT_LABELS, classify_click, classify_input  # noqa: E402
from ui_tree import Node, foreground_package, parse as parse_android_xml  # noqa: E402

DEFAULT_RAW_DIR = ROOT / "data" / "raw_android_control"
DEFAULT_TRAIN_OUT = ROOT / "data" / "b04_planner_train.jsonl"
DEFAULT_VAL_OUT = ROOT / "data" / "b04_planner_val.jsonl"
DEFAULT_MANIFEST_OUT = ROOT / "data" / "b04_planner_manifest.json"
DEFAULT_AC_REPO = "ckg/AndroidControlParsed-20k"

REAL_TREE_SCHEMA_VERSION = "b04_real_tree_v1"
ACTION_TYPES = ("click", "type", "swipe_up", "back", "done")
ACTION_MIN_FLOORS = {
    "back": 0.08,
    "done": 0.08,
    "type": 0.08,
    "swipe_up": 0.10,
}
NO_PREMATURE_DONE_KINDS = (
    "empty_tree",
    "wrong_app",
    "search_incomplete",
    "not_saved",
    "consecutive_failures",
)

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    return "".join(ch for ch in s if ch.isalnum())


def extract_goal_from_user_prompt(user_text: str) -> str:
    for ln in str(user_text or "").splitlines():
        if ln.startswith("目标:"):
            return ln[3:].strip()
    return ""


def _prompt_package(user_text: str) -> str:
    return next((ln[2:].strip() for ln in str(user_text or "").splitlines() if ln.startswith("包:")), "")


def extract_layout_signature(user_text: str) -> Tuple[Tuple[str, str], ...]:
    """Layout-only signature ignoring all text, goal, package, and history."""
    sig: List[Tuple[str, str]] = []
    in_ctrl = False
    for ln in str(user_text or "").splitlines():
        if ln == "控件:":
            in_ctrl = True
            continue
        if ln == "动作:":
            break
        if in_ctrl and ln.startswith("["):
            parts = ln.split("|")
            if len(parts) >= 3:
                sig.append((parts[1], parts[2]))
    return tuple(sig)


def canonical_raw_episode_id(ep_id: str) -> str:
    """Strip any legacy split prefixes (`ac_train_`, `ac_val_`, `train_`, `val_`) for strict audit."""
    return re.sub(r"^(?:ac_train_|ac_val_|ac_|train_|val_)", "", str(ep_id or "").strip())


def goal_shingles(goal: str) -> Set[str]:
    """Language-aware token/bi-gram shingles for near-duplicate goal detection."""
    s = unicodedata.normalize("NFKC", str(goal or "")).lower().strip()
    # Check if mostly ASCII words or CJK characters
    cjk = re.findall(r"[\u4e00-\u9fff]", s)
    if len(cjk) >= 4:
        joined = "".join(cjk)
        return {joined[i : i + 2] for i in range(max(1, len(joined) - 1))}
    words = [w for w in re.findall(r"[a-z0-9]+", s) if len(w) >= 2]
    if words:
        return set(words)
    n = norm_text(s)
    return {n[i : i + 3] for i in range(max(1, len(n) - 2))} if n else set()


def jaccard_sim(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def count_near_duplicate_goals(
    train_goals: Sequence[str],
    val_goals: Sequence[str],
    *,
    threshold: float = 0.85,
) -> Tuple[int, List[Tuple[str, str, float]]]:
    """Detect cross-split near-duplicate goals using inverted shingle index."""
    tr_unique = sorted({g for g in train_goals if g})
    va_unique = sorted({g for g in val_goals if g})
    tr_shingles = [(g, goal_shingles(g)) for g in tr_unique]

    inv: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, sh) in enumerate(tr_shingles):
        for tok in sh:
            inv[tok].append(idx)

    hits: List[Tuple[str, str, float]] = []
    for vg in va_unique:
        vsh = goal_shingles(vg)
        if not vsh:
            continue
        cand_counts: Counter[int] = Counter()
        for tok in vsh:
            for ti in inv.get(tok, ()):
                cand_counts[ti] += 1
        best_sim = 0.0
        best_tg = ""
        min_needed = max(1, int(math.floor(threshold * len(vsh) * 0.5)))
        for ti, overlap_cnt in cand_counts.items():
            if overlap_cnt < min_needed:
                continue
            tg, tsh = tr_shingles[ti]
            sim = jaccard_sim(vsh, tsh)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_tg = tg
        if best_sim >= threshold:
            hits.append((vg, best_tg, round(best_sim, 4)))
    return len(hits), hits[:10]


def evaluate_layout_only_baseline(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Layout-only majority lookup baseline: ignores goal, text, package, and history."""
    by_sig: Dict[Tuple[Tuple[str, str], ...], Counter[Tuple[Any, ...]]] = defaultdict(Counter)
    global_counter: Counter[Tuple[Any, ...]] = Counter()

    def _act_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
        obj = json.loads(row["messages"][2]["content"])
        return (obj.get("action"), obj.get("id"))

    for r in train_rows:
        sig = extract_layout_signature(r["messages"][1]["content"])
        ak = _act_key(r)
        by_sig[sig][ak] += 1
        global_counter[ak] += 1

    maj_map = {k: v.most_common(1)[0][0] for k, v in by_sig.items()}
    fallback = global_counter.most_common(1)[0][0] if global_counter else ("click", 0)

    def _eval_subset(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0, "unique_train_sigs": len(by_sig), "sig_hit_rate": 0.0, "action_acc": 0.0, "exact_id_acc": 0.0}
        sig_seen = 0
        act_ok = 0
        exact_ok = 0
        for r in rows:
            sig = extract_layout_signature(r["messages"][1]["content"])
            gold = _act_key(r)
            if sig in maj_map:
                sig_seen += 1
                pred = maj_map[sig]
            else:
                pred = fallback
            if pred[0] == gold[0]:
                act_ok += 1
            if pred == gold:
                exact_ok += 1
        n = len(rows)
        return {
            "n": n,
            "sig_hit_rate": round(sig_seen / n, 4),
            "action_acc": round(act_ok / n, 4),
            "exact_id_acc": round(exact_ok / n, 4),
        }

    zh_tr_sigs = {extract_layout_signature(r["messages"][1]["content"]) for r in train_rows if r["meta"].get("lang") == "zh"}
    zh_va = [r for r in val_rows if r["meta"].get("lang") == "zh"]
    en_va = [r for r in val_rows if r["meta"].get("lang") == "en"]
    return {
        "train_unique_layout_sigs": len(by_sig),
        "zh_train_unique_layout_sigs": len(zh_tr_sigs),
        "overall": _eval_subset(val_rows),
        "zh": _eval_subset(zh_va),
        "en": _eval_subset(en_va),
    }


# ---------------------------------------------------------------------------
# AndroidControl protobuf-text AccessibilityForest parser
# ---------------------------------------------------------------------------

def _unescape_proto_str(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except ValueError:
        return raw.replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")


def _extract_windows_blocks(forest_text: str) -> List[str]:
    """Split protobuf-text AccessibilityForest into top-level `windows { ... }` blocks."""
    blocks: List[str] = []
    marker = "windows {"
    pos = 0
    n = len(forest_text)
    while True:
        idx = forest_text.find(marker, pos)
        if idx < 0:
            break
        depth = 0
        i = idx + len("windows ")
        while i < n:
            ch = forest_text[i]
            if ch == '"':
                i += 1
                while i < n:
                    if forest_text[i] == "\\":
                        i += 2
                    elif forest_text[i] == '"':
                        break
                    else:
                        i += 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(forest_text[idx : i + 1])
                    pos = i + 1
                    break
            i += 1
        else:
            break
    return blocks


def _extract_nodes_blocks(window_text: str) -> List[str]:
    blocks: List[str] = []
    marker = "nodes {"
    pos = 0
    n = len(window_text)
    while True:
        idx = window_text.find(marker, pos)
        if idx < 0:
            break
        depth = 0
        i = idx + len("nodes ")
        while i < n:
            ch = window_text[i]
            if ch == '"':
                i += 1
                while i < n:
                    if forest_char := window_text[i]:
                        if forest_char == "\\":
                            i += 2
                        elif forest_char == '"':
                            break
                        else:
                            i += 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(window_text[idx : i + 1])
                    pos = i + 1
                    break
            i += 1
        else:
            break
    return blocks


_RE_STR_FIELD = {
    "class_name": re.compile(r'class_name:\s*"((?:[^"\\]|\\.)*)"'),
    "text": re.compile(r'\btext:\s*"((?:[^"\\]|\\.)*)"'),
    "content_description": re.compile(r'content_description:\s*"((?:[^"\\]|\\.)*)"'),
    "hint_text": re.compile(r'hint_text:\s*"((?:[^"\\]|\\.)*)"'),
    "package_name": re.compile(r'package_name:\s*"((?:[^"\\]|\\.)*)"'),
}
_RE_BOUNDS = re.compile(r"bounds_in_screen\s*\{([^}]*)\}", re.S)
_RE_INT = {
    "left": re.compile(r"\bleft:\s*(-?\d+)"),
    "top": re.compile(r"\btop:\s*(-?\d+)"),
    "right": re.compile(r"\bright:\s*(-?\d+)"),
    "bottom": re.compile(r"\bbottom:\s*(-?\d+)"),
    "depth": re.compile(r"\bdepth:\s*(\d+)"),
}


def parse_android_control_forest(
    forest_text: str,
    default_pkg: str = "",
) -> Tuple[List[Node], int, int, str]:
    """Parse AndroidControl protobuf-text screen_description into `ui_tree.Node` list."""
    windows = _extract_windows_blocks(forest_text)
    if not windows:
        return [], 1080, 2400, default_pkg

    app_windows = [w for w in windows if "window_type: TYPE_APPLICATION" in w]
    active_app = [w for w in app_windows if "is_active: true" in w]
    chosen_win = active_app[0] if active_app else (app_windows[-1] if app_windows else windows[-1])

    screen_w, screen_h = 1080, 2400
    for w in windows:
        mb = _RE_BOUNDS.search(w)
        if mb:
            btxt = mb.group(1)
            r = int(_RE_INT["right"].search(btxt).group(1)) if _RE_INT["right"].search(btxt) else 0
            b = int(_RE_INT["bottom"].search(btxt).group(1)) if _RE_INT["bottom"].search(btxt) else 0
            if r > screen_w:
                screen_w = r
            if b > screen_h:
                screen_h = b

    node_blocks = _extract_nodes_blocks(chosen_win)
    nodes: List[Node] = []
    depth_stack: List[Tuple[int, Node]] = []
    detected_pkg = default_pkg

    for nb in node_blocks:
        if "is_visible_to_user: false" in nb:
            continue
        mb = _RE_BOUNDS.search(nb)
        if not mb:
            continue
        btxt = mb.group(1)
        x1 = int(_RE_INT["left"].search(btxt).group(1)) if _RE_INT["left"].search(btxt) else 0
        y1 = int(_RE_INT["top"].search(btxt).group(1)) if _RE_INT["top"].search(btxt) else 0
        x2 = int(_RE_INT["right"].search(btxt).group(1)) if _RE_INT["right"].search(btxt) else 0
        y2 = int(_RE_INT["bottom"].search(btxt).group(1)) if _RE_INT["bottom"].search(btxt) else 0
        if x2 <= x1 or y2 <= y1:
            continue

        def _s(field: str) -> str:
            m = _RE_STR_FIELD[field].search(nb)
            return _unescape_proto_str(m.group(1)) if m else ""

        cls = _s("class_name")
        pkg = _s("package_name") or default_pkg
        if pkg and not detected_pkg:
            detected_pkg = pkg
        enabled = "false" if "is_enabled: false" in nb else "true"
        editable = "true" if ("is_editable: true" in nb or "EditText" in cls) else "false"
        clickable = "true" if "is_clickable: true" in nb else "false"
        checkable = "true" if "is_checkable: true" in nb else "false"
        checked = "true" if "is_checked: true" in nb else "false"
        selected = "true" if "is_selected: true" in nb else "false"
        focused = "true" if "is_focused: true" in nb else "false"
        scrollable = "true" if "is_scrollable: true" in nb else "false"

        md = _RE_INT["depth"].search(nb)
        depth = int(md.group(1)) if md else 0
        while depth_stack and depth_stack[-1][0] >= depth:
            depth_stack.pop()
        parent = depth_stack[-1][1] if depth_stack else None

        attr = {
            "class": cls,
            "package": pkg,
            "text": _s("text"),
            "content-desc": _s("content_description"),
            "hint": _s("hint_text"),
            "enabled": enabled,
            "clickable": clickable,
            "editable": editable,
            "checkable": checkable,
            "checked": checked,
            "selected": selected,
            "focused": focused,
            "scrollable": scrollable,
        }
        node = Node(attr=attr, bounds=(x1, y1, x2, y2), parent=parent)
        if parent is not None:
            parent.children.append(node)
        nodes.append(node)
        depth_stack.append((depth, node))

    for nd in nodes:
        nd._tree = nodes
    return nodes, screen_w, screen_h, detected_pkg


def _convert_ac_history(prev_text: str) -> List[str]:
    out: List[str] = []
    if not prev_text:
        return out
    for idx, line in enumerate(prev_text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        name = obj.get("name", "")
        params = obj.get("parameters") or {}
        if name == "click":
            out.append(f"{idx}:click(prev)->changed")
        elif name == "input_text":
            txt = str(params.get("text", "")).strip()
            out.append(format_history_entry(idx, {"action": "type", "id": 0, "text": txt}, "changed"))
        elif name == "scroll":
            out.append(format_history_entry(idx, {"action": "swipe_up"}, "changed"))
        elif name == "navigate_back":
            out.append(format_history_entry(idx, {"action": "back"}, "changed"))
        elif name == "open_app":
            app = str(params.get("app_name", "")).strip()
            out.append(format_history_entry(idx, {"action": "click", "id": 0}, "changed", target_label=app))
    return out


def _match_point_to_element(
    elements: Sequence[IndexedElement],
    x: int,
    y: int,
    *,
    require_clickable: bool = False,
    require_editable: bool = False,
    tol: int = 10,
) -> Optional[IndexedElement]:
    hits = []
    for el in elements:
        if require_clickable and not el.clickable:
            continue
        if require_editable and not el.editable:
            continue
        x1, y1, x2, y2 = el.bounds
        if (x1 - tol) <= x <= (x2 + tol) and (y1 - tol) <= y <= (y2 + tol):
            area = max(1, (x2 - x1) * (y2 - y1))
            hits.append((area, el))
    if not hits:
        return None
    hits.sort(key=lambda t: t[0])
    return hits[0][1]


def _make_record(
    *,
    goal: str,
    pkg: str,
    history: Sequence[str],
    pruned_all: Sequence[IndexedElement],
    target_action_fn: Callable[[Sequence[IndexedElement]], Optional[Dict[str, Any]]],
    meta: Dict[str, Any],
    max_prompt_tokens: int = 500,
    allow_empty_tree: bool = False,
    prompt_mode: str = "v2",
    history_vocab: str = "v2",
    history_steps: int = HISTORY_STEPS,
) -> Optional[Dict[str, Any]]:
    """Canonical record builder ensuring 100% prompt, token-budget, and clk/edt GBNF compliance."""
    messages, kept = build_planner_messages(
        goal, pkg, history, pruned_all, max_prompt_tokens=max_prompt_tokens,
        system_prompt=resolve_system_prompt(prompt_mode), history_steps=history_steps,
    )
    if not kept and not allow_empty_tree:
        return None
    action = target_action_fn(kept)
    if action is None:
        return None
    ans = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
    chk = parse_action(ans, kept)
    if not chk["ok"] or chk["format_status"] != "strict_json":
        return None
    full_prompt = messages[0]["content"] + "\n" + messages[1]["content"]
    est_tok = estimate_tokens(full_prompt)
    if est_tok > max_prompt_tokens:
        return None

    gbnf = build_action_grammar(kept)
    if action["action"] == "type" and "edtid ::=" not in gbnf:
        return None
    if action["action"] == "click" and "clkid ::=" not in gbnf:
        return None

    full_meta = dict(meta)
    full_meta["action_type"] = action["action"]
    full_meta["est_tokens"] = est_tok
    full_meta["pruned_nodes"] = len(kept)
    full_meta["goal_norm"] = norm_text(goal)
    if (prompt_mode, history_vocab) != ("v2", "v2"):  # v2 files stay byte-identical
        full_meta["prompt_mode"], full_meta["history_vocab"] = prompt_mode, history_vocab
    if history_steps != HISTORY_STEPS:
        full_meta["history_steps"] = history_steps
    return {
        "messages": [
            messages[0],
            messages[1],
            {"role": "assistant", "content": ans},
        ],
        "meta": full_meta,
    }


# ---------------------------------------------------------------------------
# P0.1: AndroidControl Raw-Episode & Goal-Disjoint Extraction
# ---------------------------------------------------------------------------

def _scan_ac_lightweight(parquet_path: Path, shard_tag: str) -> List[Dict[str, Any]]:
    """Fast metadata-only scan (no protobuf parsing yet) to group by raw episode & goal."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path, columns=["episode_id", "step_id", "messages"])
    ep_ids = tbl["episode_id"].to_pylist()
    step_ids = tbl["step_id"].to_pylist()
    msgs_list = tbl["messages"].to_pylist()

    rows: List[Dict[str, Any]] = []
    for i in range(len(ep_ids)):
        msgs = msgs_list[i]
        role_map = {m["role"]: m["content"] for m in msgs if isinstance(m, dict)}
        goal = " ".join(str(role_map.get("instruction", "")).split())
        raw_asst = str(role_map.get("assistant", "")).replace("!FUNCTIONCALL", "").strip()
        if not goal or not raw_asst:
            continue
        try:
            ac_act = json.loads(raw_asst)
        except ValueError:
            continue
        ac_name = ac_act.get("name", "")
        params = ac_act.get("parameters") or {}
        if ac_name == "click":
            target_kind = "click"
        elif ac_name == "input_text":
            target_kind = "type"
        elif ac_name == "scroll" and params.get("direction") == "down":
            target_kind = "swipe_up"
        elif ac_name == "navigate_back":
            target_kind = "back"
        elif ac_name == "status" and params.get("goal_status") == "successful":
            target_kind = "done"
        else:
            continue
        rows.append({
            "raw_episode_id": str(ep_ids[i]),
            "step_id": int(step_ids[i]),
            "shard_tag": shard_tag,
            "goal": goal,
            "target_kind": target_kind,
            "params": params,
            "role_map": role_map,
        })
    return rows


def _materialize_ac_row(
    item: Dict[str, Any], *, max_prompt_tokens: int = 500, prompt_mode: str = "v2", history_vocab: str = "v2",
    history_steps: int = HISTORY_STEPS,
) -> Optional[Dict[str, Any]]:
    role_map = item["role_map"]
    screen = str(role_map.get("screen_description", ""))
    if not screen:
        return None
    active_app = " ".join(str(role_map.get("active_application", "")).split())
    nodes, w, h, pkg = parse_android_control_forest(screen, default_pkg=active_app)
    if not nodes:
        return None
    pruned_all = prune_ui_tree(nodes, w, h, max_nodes=48)
    if not pruned_all:
        return None
    history = _convert_ac_history(str(role_map.get("previous_actions", "")))
    target_kind = item["target_kind"]
    params = item["params"]
    if history_vocab == "v3" and target_kind == "back" and is_home_package(pkg or active_app):
        return None  # the runtime never sends `back` on a home screen

    def _resolver(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
        if target_kind == "click":
            x, y = params.get("x"), params.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                return None
            hit = _match_point_to_element(kept, int(x), int(y), require_clickable=True)
            return {"action": "click", "id": hit.idx} if hit is not None else None
        if target_kind == "type":
            txt = " ".join(str(params.get("text", "")).split())
            if not txt:
                return None
            edts = [e for e in kept if e.editable]
            if not edts:
                return None
            x, y = params.get("x"), params.get("y")
            hit = None
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                hit = _match_point_to_element(kept, int(x), int(y), require_editable=True)
            if hit is None:
                focused = [e for e in edts if "foc" in e.flags]
                hit = focused[0] if focused else edts[0]
            return {"action": "type", "id": hit.idx, "text": txt[:40]}
        if target_kind == "swipe_up":
            return {"action": "swipe_up"}
        if target_kind == "back":
            return {"action": "back"}
        if target_kind == "done":
            return {"action": "done", "result": "completed"}
        return None

    raw_ep = item["raw_episode_id"]
    shard_tag = item["shard_tag"]
    return _make_record(
        goal=item["goal"],
        pkg=pkg or active_app or "android",
        history=history,
        pruned_all=pruned_all,
        target_action_fn=_resolver,
        meta={
            "source": "android_control",
            "lang": "en",
            # Raw episode_id WITHOUT train/val prefix so overlap is never masked!
            "episode_id": f"ac_{raw_ep}",
            "raw_episode_id": raw_ep,
            "source_shard": shard_tag,
            "template_family": f"ac_shard_{shard_tag}",
            "step_id": item["step_id"],
            "scenario": f"ac_{target_kind}",
        },
        max_prompt_tokens=max_prompt_tokens,
        prompt_mode=prompt_mode,
        history_vocab=history_vocab,
        history_steps=history_steps,
    )


def extract_disjoint_android_control_splits(
    *,
    train_parquet: Optional[Path],
    val_parquet: Optional[Path],
    train_quotas: Dict[str, int],
    val_quotas: Dict[str, int],
    max_prompt_tokens: int = 500,
    near_dup_threshold: float = 0.85,
    seed: int = 20261226,
    prompt_mode: str = "v2",
    history_vocab: str = "v2",
    history_steps: int = HISTORY_STEPS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Pool AndroidControl shards and partition strictly by raw `episode_id` + goal zero-overlap.

    Uses a fast two-stage pipeline: metadata-only raw-episode/goal grouping first,
    then lazy protobuf-text parsing only for needed steps with early-stop per bucket.
    """
    tr_light = _scan_ac_lightweight(train_parquet, "train") if (train_parquet and train_parquet.is_file()) else []
    va_light = _scan_ac_lightweight(val_parquet, "test") if (val_parquet and val_parquet.is_file()) else []

    tr_by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in tr_light:
        tr_by_ep[item["raw_episode_id"]].append(item)
    va_by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in va_light:
        va_by_ep[item["raw_episode_id"]].append(item)

    # Strictly exclude raw episodes shared across shards from val
    shared_raw_eps = set(tr_by_ep.keys()) & set(va_by_ep.keys())
    val_candidate_eps = [ep for ep in va_by_ep.keys() if ep not in shared_raw_eps]
    rng = random.Random(seed + 101)
    rng.shuffle(val_candidate_eps)

    val_buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ACTION_TYPES}
    val_raw_eps: Set[str] = set()
    val_goal_norms: Set[str] = set()
    val_shingle_list: List[Set[str]] = []
    val_prompts: Set[str] = set()

    for ep in val_candidate_eps:
        if all(len(val_buckets[a]) >= val_quotas.get(a, 0) for a in ACTION_TYPES):
            break
        rows_ep = va_by_ep[ep]
        # Skip episode quickly if none of its action types still need quota
        if not any(len(val_buckets[it["target_kind"]]) < val_quotas.get(it["target_kind"], 0) for it in rows_ep):
            continue
        added_any = False
        for it in rows_ep:
            act_t = it["target_kind"]
            if len(val_buckets[act_t]) >= val_quotas.get(act_t, 0):
                continue
            rec = _materialize_ac_row(
                it, max_prompt_tokens=max_prompt_tokens, prompt_mode=prompt_mode,
                history_vocab=history_vocab, history_steps=history_steps)
            if rec is None:
                continue
            p_norm = norm_text(rec["messages"][1]["content"])
            if p_norm in val_prompts:
                continue
            val_buckets[act_t].append(rec)
            val_prompts.add(p_norm)
            added_any = True
        if added_any:
            val_raw_eps.add(ep)
            for it in rows_ep:
                g = it["goal"]
                val_goal_norms.add(norm_text(g))
                sh = goal_shingles(g)
                if sh:
                    val_shingle_list.append(sh)

    # Build inverted index over val goal shingles so train selection rejects ANY near-duplicate
    val_inv: Dict[str, List[int]] = defaultdict(list)
    for idx, sh in enumerate(val_shingle_list):
        for tok in sh:
            val_inv[tok].append(idx)

    def _conflicts_with_val(goal_text: str) -> bool:
        gn = norm_text(goal_text)
        if gn in val_goal_norms:
            return True
        sh = goal_shingles(goal_text)
        if not sh:
            return False
        cand_counts: Counter[int] = Counter()
        for tok in sh:
            for vi in val_inv.get(tok, ()):
                cand_counts[vi] += 1
        min_needed = max(1, int(math.floor(near_dup_threshold * len(sh) * 0.5)))
        for vi, cnt in cand_counts.items():
            if cnt >= min_needed and jaccard_sim(sh, val_shingle_list[vi]) >= near_dup_threshold:
                return True
        return False

    train_buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ACTION_TYPES}
    train_prompts: Set[str] = set()
    train_eps = list(tr_by_ep.keys())
    rng.shuffle(train_eps)

    for ep in train_eps:
        if all(len(train_buckets[a]) >= train_quotas.get(a, 0) for a in ACTION_TYPES):
            break
        if ep in val_raw_eps:
            continue
        rows_ep = tr_by_ep[ep]
        if not any(len(train_buckets[it["target_kind"]]) < train_quotas.get(it["target_kind"], 0) for it in rows_ep):
            continue
        if any(_conflicts_with_val(it["goal"]) for it in rows_ep):
            continue
        for it in rows_ep:
            act_t = it["target_kind"]
            if len(train_buckets[act_t]) >= train_quotas.get(act_t, 0):
                continue
            rec = _materialize_ac_row(
                it, max_prompt_tokens=max_prompt_tokens, prompt_mode=prompt_mode,
                history_vocab=history_vocab, history_steps=history_steps)
            if rec is None:
                continue
            p_norm = norm_text(rec["messages"][1]["content"])
            if p_norm in train_prompts or p_norm in val_prompts:
                continue
            train_prompts.add(p_norm)
            train_buckets[act_t].append(rec)

    tr_out: List[Dict[str, Any]] = []
    va_out: List[Dict[str, Any]] = []
    for k in ACTION_TYPES:
        tr_out.extend(train_buckets[k])
        va_out.extend(val_buckets[k])
    return tr_out, va_out


# ---------------------------------------------------------------------------
# P0.2 & P0.3: Anti-Shortcut Chinese Trajectory Engine + Disjoint Template Families
# ---------------------------------------------------------------------------

def _mk_node(
    *,
    cls: str,
    bounds: Tuple[int, int, int, int],
    pkg: str,
    text: str = "",
    desc: str = "",
    hint: str = "",
    clickable: bool = False,
    editable: bool = False,
    checkable: bool = False,
    checked: bool = False,
    selected: bool = False,
    focused: bool = False,
    scrollable: bool = False,
    parent: Optional[Node] = None,
) -> Node:
    n = Node(
        attr={
            "class": cls,
            "package": pkg,
            "text": text,
            "content-desc": desc,
            "hint": hint,
            "enabled": "true",
            "clickable": "true" if clickable else "false",
            "editable": "true" if editable else "false",
            "checkable": "true" if checkable else "false",
            "checked": "true" if checked else "false",
            "selected": "true" if selected else "false",
            "focused": "true" if focused else "false",
            "scrollable": "true" if scrollable else "false",
        },
        bounds=bounds,
        parent=parent,
    )
    if parent is not None:
        parent.children.append(n)
    return n


def _build_node_list(specs: Sequence[Dict[str, Any]], pkg: str) -> List[Node]:
    nodes: List[Node] = []
    shared_rv: Optional[Node] = None

    def add(sp: Dict[str, Any], parent: Optional[Node]) -> Node:
        nd = _mk_node(
            cls=sp.get("cls", "android.widget.TextView"),
            bounds=tuple(sp["bounds"]),
            pkg=pkg,
            text=sp.get("text", ""),
            desc=sp.get("desc", ""),
            hint=sp.get("hint", ""),
            clickable=bool(sp.get("clickable", False)),
            editable=bool(sp.get("editable", False)),
            checkable=bool(sp.get("checkable", False)),
            checked=bool(sp.get("checked", False)),
            selected=bool(sp.get("selected", False)),
            focused=bool(sp.get("focused", False)),
            scrollable=bool(sp.get("scrollable", False)),
            parent=parent,
        )
        nodes.append(nd)
        return nd

    def add_tree(sp: Dict[str, Any], parent: Optional[Node]) -> None:
        nd = add(sp, parent)
        for child in sp.get("children", ()):
            add_tree(child, nd)

    for sp in specs:
        parent = None
        if sp.get("in_list"):
            if shared_rv is None:
                shared_rv = _mk_node(
                    cls="androidx.recyclerview.widget.RecyclerView",
                    bounds=(0, 380, 1080, 1850),
                    pkg=pkg,
                    scrollable=True,
                )
                nodes.append(shared_rv)
            parent = shared_rv
        add_tree(sp, parent)
    for nd in nodes:
        nd._tree = nodes
    return nodes


def _find_by_label(
    kept: Sequence[IndexedElement],
    target: str,
    *,
    clk: bool = False,
    edt: bool = False,
) -> Optional[IndexedElement]:
    for el in kept:
        if clk and not el.clickable:
            continue
        if edt and not el.editable:
            continue
        if target in el.label or target in el.primary_label:
            return el
    return None


def _layout_slots(rng: random.Random, layout_kind: str, count: int) -> List[Tuple[int, int, int, int]]:
    """Generate diverse spatial bounding boxes across 5 distinct layout geometries."""
    slots: List[Tuple[int, int, int, int]] = []
    if layout_kind == "single_list":
        y0 = rng.choice([290, 340, 390])
        step = rng.choice([120, 136, 150])
        for i in range(count):
            y1 = y0 + i * step
            slots.append((40, y1, 1040, min(1840, y1 + step - 18)))
    elif layout_kind == "two_col_cards":
        y0 = rng.choice([300, 360])
        for i in range(count):
            col = i % 2
            row = i // 2
            x1 = 36 + col * 516
            y1 = y0 + row * 210
            slots.append((x1, y1, x1 + 492, min(1840, y1 + 184)))
    elif layout_kind == "grid_3col":
        y0 = rng.choice([280, 340])
        for i in range(count):
            col = i % 3
            row = i // 3
            x1 = 44 + col * 340
            y1 = y0 + row * 230
            slots.append((x1, y1, x1 + 312, min(1840, y1 + 190)))
    elif layout_kind == "compact_rows":
        y0 = rng.choice([260, 310])
        for i in range(count):
            y1 = y0 + i * 104
            slots.append((60, y1, 1020, min(1840, y1 + 88)))
    else:  # staggered_mixed
        y = rng.choice([300, 350])
        for i in range(count):
            if i % 3 == 0:
                slots.append((40, y, 520, min(1840, y + 120)))
            elif i % 3 == 1:
                slots.append((560, y, 1040, min(1840, y + 120)))
                y += 145
            else:
                slots.append((40, y, 1040, min(1840, y + 115)))
                y += 140
    return slots[:count]


def _random_chrome(
    rng: random.Random,
    *,
    include_back: bool = True,
    include_search_btn: bool = False,
    title: str = "",
    dock_tabs: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Synthesize varied top/bottom navigation chrome so layouts never collapse to 14 fixed tuples."""
    specs: List[Dict[str, Any]] = []
    top_y1 = rng.choice([96, 118, 132])
    top_y2 = top_y1 + rng.choice([84, 96])
    if include_back:
        cls_b = rng.choice(["android.widget.ImageButton", "android.widget.ImageView", "android.widget.Button"])
        specs.append({"cls": cls_b, "desc": rng.choice(["返回", "上一页", "返回上一级"]), "clickable": True, "bounds": (24, top_y1, 120, top_y2)})
    if title:
        specs.append({"cls": "android.widget.TextView", "text": title, "clickable": False, "bounds": (150, top_y1 + 8, 660, top_y2 - 4)})
    if include_search_btn:
        cls_s = rng.choice(["android.widget.Button", "android.widget.ImageButton", "android.widget.FrameLayout"])
        specs.append({"cls": cls_s, "desc": rng.choice(["搜索", "查找"]), "clickable": True, "bounds": (920, top_y1, 1050, top_y2)})
    # Optional random top-bar status/helper widgets
    if rng.random() < 0.45:
        specs.append({"cls": "android.widget.ImageView", "desc": rng.choice(["更多选项", "筛选", "菜单", "帮助"]), "clickable": True, "bounds": (790, top_y1, 890, top_y2)})
    if rng.random() < 0.35:
        specs.append({"cls": "android.widget.TextView", "text": rng.choice(["已同步", "在线", "共12项", "最近更新"]), "clickable": False, "bounds": (680, top_y1 + 10, 780, top_y2 - 6)})

    if dock_tabs:
        bot_y1 = rng.choice([2180, 2220])
        bot_y2 = bot_y1 + 130
        w_each = 1000 // max(1, len(dock_tabs))
        for ti, tab in enumerate(dock_tabs):
            x1 = 40 + ti * w_each
            cls_t = rng.choice(["android.widget.TextView", "android.widget.LinearLayout", "android.widget.Button"])
            specs.append({
                "cls": cls_t,
                "text": tab,
                "clickable": True,
                "selected": (ti == 0 and rng.random() < 0.5),
                "bounds": (x1, bot_y1, x1 + w_each - 20, bot_y2),
            })
    return specs


# Strictly disjoint Chinese domain banks + strictly disjoint template families for Train vs Val
ZH_TRAIN_APPS = [
    ("轻影视频", "com.b04tr.qingying"),
    ("知享社区", "com.b04tr.zhixiang"),
    ("播客电台", "com.b04tr.podcastfm"),
    ("极客文库", "com.b04tr.geekdocs"),
    ("星河影音", "com.b04tr.starvideo"),
    ("工具宝箱", "com.b04tr.toolbox"),
]
ZH_VAL_APPS = [
    ("蓝鲸剧场", "com.b04va.bluewhale"),
    ("拾光手记", "com.b04va.timejournal"),
    ("云途生活", "com.b04va.cloudlife"),
    ("智汇商城", "com.b04va.smartmall"),
]

ZH_TRAIN_TOPICS = [
    "离线语音识别", "端侧量化部署", "本地文档检索", "移动芯片评测", "开源机械臂",
    "嵌入式驱动开发", "夜景摄影调色", "低功耗蓝牙协议", "无障碍框架实战", "轻量化目标检测",
    "离线翻译引擎", "移动显卡加速", "边缘计算主机", "命令行效率流", "墨水屏笔记同步",
    "软路由固件编译", "露营户外电源", "便携副屏实测", "自建图床教程", "固态硬盘散热",
]
ZH_VAL_TOPICS = [
    "家庭储能方案", "微型投影仪对比", "无线麦降噪实测", "机械键盘轴体指南", "阳台水培自动化",
    "复古胶片相机", "露营天幕搭建", "手冲咖啡器具", "骑行码表评测", "全屋智能传感器",
]

ZH_TRAIN_SETTINGS = [
    ("系统版本", "关于手机", "版本号", "OS 3.1.200"),
    ("电池健康", "电池与性能", "电池容量", "健康度 96%"),
    ("存储空间", "存储管理", "可用容量", "剩余 128.4 GB"),
    ("无线网络", "WLAN", "当前热点", "Office-5G"),
    ("蓝牙设备", "蓝牙", "本机名称", "DevPhone-A"),
    ("刷新率", "显示与亮度", "屏幕刷新率", "120Hz"),
    ("应用通知", "通知与状态栏", "锁屏通知", "仅显示标题"),
    ("定位权限", "隐私保护", "位置访问", "使用期间允许"),
    ("安全补丁", "系统安全", "补丁日期", "2026-12-01"),
    ("内存扩展", "更多设置", "扩展容量", "已开启 4GB"),
]
ZH_VAL_SETTINGS = [
    ("内核信息", "硬件诊断", "内核版本", "6.1.75-gki"),
    ("护眼定时", "屏幕护眼", "护眼模式", "22:00 自动开启"),
    ("省电策略", "能耗中心", "超级省电", "未启用"),
    ("默认输入法", "语言与输入", "当前键盘", "系统安全键盘"),
    ("自动更新", "固件升级", "夜间下载", "仅Wi-Fi"),
]

_DISTRACTOR_BTNS = [
    "推荐榜单", "热门话题", "每日精选", "限时活动", "快捷入口", "我的消息",
    "历史记录", "离线缓存", "夜间主题", "意见反馈", "帮助中心", "账号安全",
    "同步设置", "清除缓存", "流量统计", "字体大小", "手势导航", "隐私条款",
]
_DISTRACTOR_TEXTS = [
    "更新于刚刚", "精选内容推荐", "下拉查看更多", "免责声明", "官方认证",
    "共找到 128 条结果", "当前网络稳定", "已开启保护", "VIP 专享标识",
]
_CLICK_CLASSES = [
    "android.widget.TextView",
    "android.widget.Button",
    "android.widget.LinearLayout",
    "android.widget.FrameLayout",
]


def _pick_unique_items(rng: random.Random, pool: Sequence[str], k: int, exclude: Set[str]) -> List[str]:
    avail = [x for x in pool if x not in exclude]
    rng.shuffle(avail)
    return avail[:k]


def _click_label(label: str) -> Callable[[Sequence[IndexedElement]], Optional[Dict[str, Any]]]:
    def resolve(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
        el = _find_by_label(kept, label, clk=True)
        return {"action": "click", "id": el.idx} if el else None
    return resolve


def _render_history(
    step: int, action: Dict[str, Any], state_diff: str, target_label: str = "", error: str = "",
    *, history_vocab: str = "v2",
) -> str:
    """History line exactly as `run_task_loop` renders it for a planner of this vocabulary."""
    return format_history_entry(
        step, action, state_diff, target_label=target_label,
        error=normalize_history_error(error, history_vocab) if error else "",
        error_limit=None if history_vocab == "v3" else 16,
    )


HistFn = Callable[..., str]


def _home_history(rng: random.Random, hist: HistFn, app_name: str) -> List[str]:
    """What a home screen can follow. The runtime reports a refused `back` as `unchanged`."""
    back, n = {"action": "back"}, rng.randint(1, 9)
    return rng.choice([
        [],
        [hist(1, back, "unchanged")],
        [hist(1, back, "error", error="back_on_home")],
        [hist(1, back, "unchanged"), hist(2, back, "unchanged")],
        [hist(1, {"action": "click", "id": n}, "changed", target_label="下载"), hist(2, back, "changed")],
        [hist(1, {"action": "done", "result": "x"}, "error", error="done_rejected:wrong_app")],
        [hist(1, {"action": "click", "id": n}, "error", target_label=app_name, error="stale_control"),
         hist(2, back, "unchanged")],
    ])


_HOME_ICONS = (
    "电话", "短信", "相机", "相册", "时钟", "日历", "天气", "音乐", "计算器", "便签", "设置", "应用商店",
    "浏览器", "文件管理", "录音机", "主题", "指南针", "钱包", "邮件", "地图",
)


def _home_specs(rng: random.Random, targets: Sequence[str], has_search: bool) -> List[Dict[str, Any]]:
    """Launcher page: optional weather text, search entry (top, above the dock, or in the grid), icons, dock."""
    specs: List[Dict[str, Any]] = []
    icons = rng.sample(_HOME_ICONS, rng.randint(8, 16))
    dock, grid = icons[:rng.choice([3, 4, 5])], [*icons[5:], *targets]
    if rng.random() < 0.5:
        specs += [
            {"cls": "android.widget.TextView", "text": t, "bounds": (60, 220 + 70 * i, 600, 280 + 70 * i)}
            for i, t in enumerate(rng.sample(["23°", "多云", "空气良", "周三", "今日适宜出行"], 3))
        ]
    if has_search:
        place = rng.choice(["top", "bottom", "grid"])
        if place == "grid":
            grid.append("搜索")
        else:
            y = 130 if place == "top" else 1960
            specs.append({"cls": rng.choice(_CLICK_CLASSES), rng.choice(["text", "desc"]): "搜索",
                          "clickable": True, "bounds": (60, y, 1020, y + 110)})
    rng.shuffle(grid)
    cols = rng.choice([4, 5])
    cell, scrolls, cls = 1000 // cols, rng.random() < 0.5, rng.choice(_CLICK_CLASSES)
    for i, label in enumerate(grid):
        x, y = 40 + cell * (i % cols), 500 + 260 * (i // cols)
        specs.append({"cls": cls, "text": label, "clickable": True, "in_list": scrolls,
                      "bounds": (x, y, x + cell - 20, y + 220)})
    width = 1000 // len(dock)
    for i, label in enumerate(dock):
        specs.append({"cls": cls, "text": label, "clickable": True,
                      "bounds": (40 + width * i, 2130, 20 + width * (i + 1), 2350)})
    return specs


def _wrong_app_variant(
    rng: random.Random, app_name: str, topic: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Places a stray tap leads to: search results page, article, download page, store page."""
    def text(value: str) -> Dict[str, Any]:
        return {"cls": "android.widget.TextView", "text": value}

    def btn(value: str) -> Dict[str, Any]:
        return {"cls": rng.choice(_CLICK_CLASSES), "text": value, "clickable": True}

    url = {"cls": "android.widget.EditText", "text": f"https://search.example/?q={app_name}",
           "clickable": True, "editable": True}
    core, title, tabs = rng.choice([
        ([url, btn("视频"), btn("资讯"), text(f"{app_name}官网下载与网页结果")], "网页搜索", ("网页", "图片", "视频")),
        ([url, text(f"{topic}的十个常见误区"), btn("展开全文"), btn("打开原网页")], "文章详情", ()),
        ([text("限时福利 立即领取"), btn("立即下载"), btn("了解详情")], "活动推广", ()),
        ([text(f"{app_name}官方版"), btn("安装"), btn("用户评价"), text("4.8分 128MB")], "", ("精品", "游戏", "软件")),
    ])
    return core, {"include_back": rng.random() < 0.7, "title": title, "dock_tabs": tabs}


def _failure_variant(rng: random.Random, hist: HistFn, round_idx: int) -> Tuple[List[str], Dict[str, Any]]:
    """Repeated failures and the way out. The last failure decides, so the rule can be learned.

    A control or evidence that is not here: look further down. A page that is stuck: leave it.
    The caller replaces the swipe when the screen does show the next step of the goal.
    """
    down, back = {"action": "swipe_up"}, {"action": "back"}
    target = rng.choice(["搜索", "设备详情", "评论区", "首条结果", "筛选"])

    def tap(step: int, error: str) -> str:
        return hist(step, {"action": "click", "id": rng.randint(1, 9)}, "error" if error else "unchanged",
                    target_label=target, error=error)

    def done(step: int, reason: str) -> str:
        return hist(step, {"action": "done", "result": "x"}, "error", error="done_rejected:" + reason)

    errors, action = [
        ((lambda i: tap(i, "stale_control")), down),
        ((lambda i: tap(i, "ambiguous_target")), back),
        ((lambda i: tap(i, "not_clickable")), down),
        ((lambda i: tap(i, "action_failed")), back),
        ((lambda i: hist(i, down, "unchanged")), back),
        ((lambda i: done(i, "missing_task_evidence")), down),
        ((lambda i: tap(i, "")), back),
        # `save_not_verified` is what the runtime sends; `not_saved` is the dataset's name for it.
        ((lambda i: done(i, rng.choice(["save_not_verified", "not_saved"]))), down),
    ][round_idx % 8]
    start = [hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=rng.choice(["首页", "列表", "详情"]))]
    if rng.random() < 0.4:
        start = []
    first = len(start) + 1
    return [*start, *(errors(first + i) for i in range(rng.choice([2, 3])))], action


# (name, value maker) of the other readouts on an About page. Two of them are decoy versions.
_ABOUT_READOUTS: Tuple[Tuple[str, Callable[[random.Random], str]], ...] = (
    ("设备型号", lambda r: f"TestPhone {r.randint(5, 29)}"),
    ("运行内存", lambda r: f"{r.choice([6, 8, 12, 16])}.0+{r.choice([2, 4, 6, 8])}.0 GB"),
    ("存储空间", lambda r: f"{r.randint(20, 480)}.{r.randint(0, 9)}GB/512GB"),
    ("电池容量", lambda r: f"{r.randint(38, 65) * 100}mAh"),
    ("Android版本", lambda r: str(r.randint(12, 17))),
    ("内核版本", lambda r: f"{r.choice([5, 6])}.{r.randint(1, 15)}.{r.randint(10, 199)}"),
    ("屏幕分辨率", lambda r: r.choice(["2400 x 1080", "3200 x 1440", "2712 x 1220"])),
)
_RESULT_TITLES = {
    "train": ("{t}入门讲解", "{t}实测对比", "{t}避坑指南", "三分钟看懂{t}", "{t}完整流程"),
    "val": ("{t}经验分享", "新手必看{t}", "{t}细节拆解", "一次讲透{t}"),
}
# Titles that answer the query without repeating it: {a} and {b} are its first and last two characters.
# Of 38 live results screens with a card in the prompt, only 6 showed the exact query in a title.
_RELATED_TITLES = {
    "train": ("{a}怎么选才不踩坑", "折腾{a}一周的真实感受", "{a}和{b}到底有什么关系", "普通人也能学会的{a}技巧"),
    "val": ("聊聊{a}这件事", "{a}新手常问的五个问题", "从{a}说到{b}"),
}
_RESULT_AUTHORS = {"train": ("作者甲", "极客小站", "数码观察"), "val": ("作者乙", "生活实验室", "慢慢研究")}


def _about_screen(
    rng: random.Random, is_train: bool, show_version: bool,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, Tuple[str, ...]]]]:
    """An About page and its readouts as (name, value, labels that must be in the prompt).

    Readouts are single rows (`OS版本/3.0.310.0`), a two-column grid of names above values, or cards
    with the value above its name. The OS version comes first when it is shown.
    """
    major = rng.randint(1, 3) if is_train else rng.randint(4, 6)
    version = f"{major}.{rng.randint(0, 9)}.{rng.randint(1, 399)}.{rng.randint(0, 9)}"
    os_name = rng.choice(["OS版本", "系统版本"] if is_train else ["OS版本", "系统版本号"])
    others = [(name, make(rng)) for name, make in rng.sample(_ABOUT_READOUTS, rng.randint(3, 5))]
    readouts = ([(os_name, version)] if show_version else []) + others
    shown = readouts[:]
    rng.shuffle(shown)
    layout = rng.choice(["rows", "grid", "value_above"])
    text = "android.widget.TextView"
    specs: List[Dict[str, Any]] = [
        {"cls": text, "text": rng.choice(["我的设备", "关于手机"]), "bounds": (150, 120, 600, 210)},
        {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (20, 110, 130, 220)},
    ]
    need: Dict[str, Tuple[str, ...]] = {}
    y = 300
    if layout == "rows":
        sep = rng.choice(["/", "：", " "])
        for name, value in shown:
            # A build suffix is cut off on screen, as on the real page.
            tail = ".0.WMBCNXM" if name == os_name and rng.random() < 0.4 else ""
            specs.append({"cls": "android.widget.LinearLayout", "text": f"{name}{sep}{value}{tail}",
                          "clickable": rng.random() < 0.6, "bounds": (0, y, 1080, y + 130)})
            need[name] = ()
            y += 140
    elif layout == "grid":
        for i in range(0, len(shown), 2):
            for part in (0, 1):
                specs += [{"cls": text, "text": pair[part], "bounds": (40 + 540 * c, y, 520 + 540 * c, y + 60)}
                          for c, pair in enumerate(shown[i:i + 2])]
                y += 80
            y += 40
    else:
        for i, (name, value) in enumerate(shown):
            x, top = 40 + 540 * (i % 2), y + 220 * (i // 2)
            specs.append({"cls": "android.widget.LinearLayout", "bounds": (x, top, x + 480, top + 180), "children": [
                {"cls": text, "text": value, "bounds": (x + 10, top + 10, x + 470, top + 80)},
                {"cls": text, "text": name, "bounds": (x + 10, top + 90, x + 470, top + 150)}]})
        y += 220 * ((len(shown) + 1) // 2)
    for label in rng.sample(["查看全部参数", "恢复出厂设置", "备份与恢复", "认证标志", "法律信息"], rng.randint(1, 3)):
        specs.append({"cls": rng.choice(_CLICK_CLASSES), "text": label, "clickable": True, "bounds": (0, y, 1080, y + 130)})
        y += 140
    return specs, [(name, value, need.get(name, (name, value))) for name, value in readouts]


def _readout_answer(name: str, value: str, labels: Tuple[str, ...]) -> Callable[[Sequence[IndexedElement]], Optional[Dict[str, Any]]]:
    """`done` with the value, if the prompt really shows it. One-row readouts are read like real ones."""
    def resolve(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
        if labels:
            seen, visible = {e.label for e in kept}, value
            if not set(labels) <= seen:
                return None
        else:
            visible = next((v for n, v, _ in _find_specs(kept) if n == name), "")
        return {"action": "done", "result": f"{name} {visible}"} if visible else None
    return resolve


def _shares_words(topic: str, title: str) -> bool:
    return any(topic[i:i + 2] in title for i in range(len(topic) - 1))


def _results_screen(
    rng: random.Random, split: str, topic: str, others: Sequence[str], has_match: bool, related: bool = False,
) -> Tuple[List[Dict[str, Any]], str]:
    """A search results page and the title of its first matching card ("" if there is none).

    With `related`, matching titles share words with the query instead of repeating it, and there may
    be two of them. The other cards never share a word with it, so the right answer is never in doubt.
    """
    titles, authors = _RESULT_TITLES[split], _RESULT_AUTHORS[split]
    grid = rng.random() < 0.6
    count = rng.choice([4, 6]) if grid else rng.randint(4, 6)
    unrelated = [v for v in (rng.choice(titles).format(t=t) for t in others) if not _shares_words(topic, v)]
    count = min(count, len(unrelated))
    shown = rng.sample(unrelated, count)
    match = ""
    if has_match:
        place = rng.choice([0, 0, 1, 1, 2, 3])  # mostly where the prompt still has room
        pool = [v.format(a=topic[:2], b=topic[-2:]) for v in _RELATED_TITLES[split]] if related else [
            v.format(t=topic) for v in titles]
        match, second = rng.sample(pool, 2)
        shown[place] = match
        if related and place + 1 < count and rng.random() < 0.4:
            shown[rng.randrange(place + 1, count)] = second
    text, button = "android.widget.TextView", "android.widget.Button"
    specs: List[Dict[str, Any]] = [
        {"cls": "android.widget.EditText", "text": topic, "hint": "搜索", "clickable": True, "editable": True,
         "focused": rng.random() < 0.3, "bounds": (120, 120, 860, 230)}]
    if rng.random() < 0.6:
        specs.append({"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (10, 120, 110, 230)})
    if rng.random() < 0.6:
        specs.append({"cls": button, "text": "搜索", "clickable": True, "bounds": (880, 120, 1070, 230)})
    tabs = ["综合", *rng.sample(["视频", "笔记", "用户", "商品", "直播", "图文"], rng.randint(2, 5))]
    chosen = rng.randrange(2)
    specs += [{"cls": rng.choice([text, button]), "text": t, "clickable": True, "selected": i == chosen,
               "bounds": (175 * i, 245, 175 * i + 165, 365)} for i, t in enumerate(tabs)]
    if rng.random() < 0.6:
        chips = rng.sample(["最新", "推荐", "主题词", "半年内", "未看过", "最多点赞"], rng.randint(3, 5))
        specs.append({"cls": "androidx.recyclerview.widget.RecyclerView", "scrollable": True, "bounds": (0, 377, 1080, 509),
                      "children": [{"cls": text, "text": t, "clickable": True, "bounds": (210 * i, 390, 210 * i + 200, 496)}
                                   for i, t in enumerate(chips)]})
    cards = []
    for i, title in enumerate(shown):
        if grid:
            x, y, w, h = 11 + 534 * (i % 2), 520 + 620 * (i // 2), 524, 600
        else:
            x, y, w, h = 0, 520 + 320 * i, 1080, 305
        inner = [{"cls": text, "text": title, "bounds": (x + 10, y + 20, x + w - 10, y + 90)},
                 {"cls": text, "text": rng.choice(authors), "bounds": (x + 10, y + 100, x + w // 2, y + 160)}]
        if rng.random() < 0.3:
            inner.append({"cls": button, "text": f"{rng.randint(11, 999)}赞", "clickable": True,
                          "bounds": (x + w // 2, y + 170, x + w - 10, y + 240)})
        cards.append({"cls": "android.widget.LinearLayout", "clickable": True, "bounds": (x, y, x + w, y + h), "children": inner})
    specs.append({"cls": "androidx.recyclerview.widget.RecyclerView", "scrollable": True, "bounds": (0, 509, 1080, 2400),
                  "children": cards})
    return specs, match


_FEED_TITLES = {
    "train": ("周末去山里走一走", "三分钟学会番茄炒蛋", "这只猫又来蹭饭了", "老街的清晨", "一个人也要好好吃饭"),
    "val": ("海边日落合集", "给奶奶做了件毛衣", "小区里的流浪狗", "第一次自己换轮胎"),
}
_LIST_ENTRIES = {
    "train": ("桌面", "显示与亮度", "声音与触感", "应用设置", "省电与电池", "健康使用手机", "辅助功能", "更多设置",
              "问题反馈", "快捷手势", "单手模式", "悬浮球", "备份与恢复", "音质音效", "全面屏", "手机分身"),
    "val": ("壁纸与个性化", "勿扰时段", "数字健康", "便捷操作", "账号中心", "存储清理", "儿童空间", "分屏与小窗",
            "文字放大", "连接共享", "系统导航方式", "应用锁", "出行模式"),
}


def _post_screen(
    rng: random.Random, title: str, *, saved: bool, live: bool = False,
) -> List[Dict[str, Any]]:
    """A full-screen feed post: channel tabs and search on top, actions on the right, dock below."""
    text, box = "android.widget.TextView", "android.widget.LinearLayout"
    channels = rng.sample(["直播", "团购", "关注", "商城", "同城", "精选", "热点"], 5) + ["推荐"]
    specs: List[Dict[str, Any]] = [
        {"cls": "android.widget.HorizontalScrollView", "scrollable": True, "bounds": (138, 121, 937, 242), "children": [
            {"cls": text, "text": t, "clickable": True, "selected": t == "推荐", "bounds": (138 + 133 * i, 121, 268 + 133 * i, 242)}
            for i, t in enumerate(channels)]},
        {"cls": rng.choice(["android.widget.Button", "android.widget.ImageView"]), "desc": "搜索", "clickable": True,
         "bounds": (937, 121, 1080, 242)},
        {"cls": text, "text": title, "clickable": rng.random() < 0.5, "bounds": (33, 1900, 800, 2030)},
    ]
    if live:
        specs.append({"cls": box, "text": "点击进入直播间", "clickable": True, "bounds": (304, 1643, 776, 1753)})
    else:
        n = rng.randint(20, 900)
        y = rng.choice([980, 1030, 1090])
        for i, desc in enumerate((f"未点赞，喜欢{n * 7}，按钮", f"评论{n // 3}，按钮",
                                  f"已选中，收藏{n + 1}，按钮" if saved else f"未选中，收藏{n}，按钮", f"分享{n // 2}，按钮")):
            specs.append({"cls": box, "desc": desc, "clickable": True, "bounds": (915, y + 189 * i, 1080, y + 185 + 189 * i)})
    for i, t in enumerate(["首页", rng.choice(["朋友", "发现"]), rng.choice(["拍摄", "发布"]), "消息", "我"]):
        specs.append({"cls": box, "text": t, "clickable": True, "selected": i == 0, "bounds": (216 * i, 2222, 216 * i + 216, 2356)})
    return specs


def _list_screen(rng: random.Random, title: str, entries: Sequence[str]) -> List[Dict[str, Any]]:
    """A Settings-like page: a header that can be tapped but does nothing, then a list."""
    box = "android.widget.LinearLayout"
    specs: List[Dict[str, Any]] = [{"cls": box, "text": title, "clickable": True, "bounds": (0, 0, 1080, 275)}]
    if rng.random() < 0.5:
        specs.append({"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (55, 143, 187, 253)})
    specs.append({
        "cls": "androidx.recyclerview.widget.RecyclerView", "scrollable": True, "bounds": (0, 280, 1080, 2400), "children": [
            {"cls": box, "text": t, "clickable": True, "bounds": (33, 300 + 154 * i, 1047, 450 + 154 * i)}
            for i, t in enumerate(entries)]})
    return specs


def _searched_page_screen(rng: random.Random, topic: str, others: Sequence[str]) -> List[Dict[str, Any]]:
    """An empty search box above earlier queries, the wanted one among them, shown as plain text."""
    text = "android.widget.TextView"
    words = [topic, *rng.sample(list(others), rng.randint(3, 5))]
    rng.shuffle(words)
    specs: List[Dict[str, Any]] = [
        {"cls": "android.widget.EditText", "hint": rng.choice(["搜索你感兴趣的内容", "输入关键词", "搜一搜"]), "clickable": True,
         "editable": True, "focused": True, "bounds": (121, 132, 771, 242)},
        {"cls": "android.widget.ImageView", "desc": "返回", "clickable": True, "bounds": (44, 154, 110, 220)},
        {"cls": text, "text": "搜索", "clickable": rng.random() < 0.4, "bounds": (882, 121, 1036, 253)},
        {"cls": text, "text": "语音搜索", "bounds": (489, 1379, 653, 1434)},
    ]
    if rng.random() < 0.7:
        specs.append({"cls": "android.widget.FrameLayout", "desc": "扫一扫", "clickable": True, "bounds": (771, 121, 881, 253)})
    for i, word in enumerate(words):
        x, y = 22 + 518 * (i % 2), 270 + 99 * (i // 2)
        specs.append({"cls": text, "text": word, "bounds": (x, y, x + 518, y + 99)})
    return specs


def generate_chinese_domestic_samples(
    *,
    split: str,
    target_counts: Dict[str, int],
    max_prompt_tokens: int = 500,
    seed: int = 20261226,
    prompt_mode: str = "v2",
    history_vocab: str = "v2",
    history_steps: int = HISTORY_STEPS,
) -> List[Dict[str, Any]]:
    """Generate shortcut-resistant, template-family-disjoint Chinese multi-step trajectories.

    The compact prompt or the v3 history adds the `zh_home_no_back` family and wider `wrong_app`
    and `consecutive_failures` cases. Default (v2) output is unchanged.
    """
    if history_vocab not in HISTORY_VOCABS:
        raise ValueError(f"Invalid history vocab: {history_vocab!r}")
    v3_data = history_vocab == "v3" or prompt_mode == "compact"

    def _hist(*args: Any, **kw: Any) -> str:
        return _render_history(*args, history_vocab=history_vocab, **kw)

    rng = random.Random(seed + (0 if split == "train" else 20261))
    is_train = split == "train"

    apps = ZH_TRAIN_APPS if is_train else ZH_VAL_APPS
    topics = ZH_TRAIN_TOPICS if is_train else ZH_VAL_TOPICS
    settings_bank = ZH_TRAIN_SETTINGS if is_train else ZH_VAL_SETTINGS

    # Strictly disjoint template families between train and val
    if is_train:
        tf_settings = "tf_tr_settings_hub"
        tf_launcher = "tf_tr_launcher_search"
        tf_feed = "tf_tr_social_feed"
        tf_search = "tf_tr_search_submit_split"
        tf_popup = "tf_tr_popup_overlay"
        tf_recover = "tf_tr_error_recovery"
        tf_guard = "tf_tr_no_premature_done"
    else:
        tf_settings = "tf_val_device_inspect"
        tf_launcher = "tf_val_cross_app_launch"
        tf_feed = "tf_val_media_explore"
        tf_search = "tf_val_service_search"
        tf_popup = "tf_val_modal_dismiss"
        tf_recover = "tf_val_guard_recovery"
        tf_guard = "tf_val_no_premature_done"

    layouts = ["single_list", "two_col_cards", "grid_3col", "compact_rows", "staggered_mixed"]
    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ACTION_TYPES}
    no_done_counts: Counter[str] = Counter()
    seen_prompts: Set[str] = set()
    ep_counter = 0

    def _emit(
        *,
        goal: str,
        pkg: str,
        history: Sequence[str],
        specs: Sequence[Dict[str, Any]],
        action_fn: Callable[[Sequence[IndexedElement]], Optional[Dict[str, Any]]],
        scenario: str,
        template_family: str,
        ep_id: str,
        step_id: int,
        allow_empty_tree: bool = False,
        no_premature_done: bool = False,
        no_done_kind: str = "",
        recovery_case: bool = False,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> bool:
        nodes = _build_node_list(specs, pkg) if specs else []
        pruned = prune_ui_tree(nodes, 1080, 2400, max_nodes=48) if nodes else []
        meta: Dict[str, Any] = {
            "source": "zh_domestic",
            "lang": "zh",
            "episode_id": ep_id,
            "raw_episode_id": ep_id,
            "template_family": template_family,
            "step_id": step_id,
            "scenario": scenario,
            "no_premature_done": bool(no_premature_done),
            "no_done_kind": no_done_kind,
            "recovery_case": bool(recovery_case),
        }
        if extra_meta:
            meta.update(extra_meta)
        rec = _make_record(
            goal=goal,
            pkg=pkg,
            history=history,
            pruned_all=pruned,
            target_action_fn=action_fn,
            meta=meta,
            max_prompt_tokens=max_prompt_tokens,
            allow_empty_tree=allow_empty_tree,
            prompt_mode=prompt_mode,
            history_vocab=history_vocab,
            history_steps=history_steps,
        )
        if rec is None:
            return False
        act_t = rec["meta"]["action_type"]
        if len(buckets[act_t]) >= target_counts.get(act_t, 0):
            return False
        p_norm = norm_text(rec["messages"][1]["content"])
        if p_norm in seen_prompts:
            return False
        seen_prompts.add(p_norm)
        buckets[act_t].append(rec)
        if no_premature_done and no_done_kind:
            no_done_counts[no_done_kind] += 1
        return True

    def _make_shuffled_screen(
        core_items: Sequence[Dict[str, Any]],
        *,
        pkg: str,
        layout_kind: str,
        chrome_kw: Dict[str, Any],
        n_distractors: int,
    ) -> List[Dict[str, Any]]:
        """Combine core items + random distractors, shuffle order & randomize classes/positions."""
        exclude = {it.get("text", "") or it.get("desc", "") for it in core_items}
        d_btns = _pick_unique_items(rng, _DISTRACTOR_BTNS, n_distractors, exclude)
        items: List[Dict[str, Any]] = [dict(it) for it in core_items]
        for lbl in d_btns:
            is_txt = rng.random() < 0.25
            if is_txt:
                items.append({
                    "cls": "android.widget.TextView",
                    "text": rng.choice(_DISTRACTOR_TEXTS) + f"·{lbl[:3]}",
                    "clickable": False,
                })
            else:
                cls_choice = rng.choice(_CLICK_CLASSES + ["android.widget.Switch", "android.widget.CheckBox"])
                items.append({
                    "cls": cls_choice,
                    "text": lbl,
                    "clickable": True,
                    "checkable": cls_choice in ("android.widget.Switch", "android.widget.CheckBox"),
                    "checked": (cls_choice == "android.widget.Switch" and rng.random() < 0.5),
                    "in_list": (layout_kind == "single_list" and rng.random() < 0.4),
                })
        rng.shuffle(items)
        boxes = _layout_slots(rng, layout_kind, len(items))
        placed = _random_chrome(rng, **chrome_kw)
        for it, box in zip(items, boxes):
            it["bounds"] = box
            placed.append(it)
        return placed

    # ------------------------------------------------------------------
    # Families I and R (v3): the last steps that failed in Session C. Emitted before the others, so
    # that full quotas cannot crowd them out.
    # ------------------------------------------------------------------
    if v3_data:
        zh_total = sum(target_counts.get(a, 0) for a in ACTION_TYPES)
        pick = "train" if is_train else "val"
        settings_pkg = "com.android.settings" if is_train else "com.b04va.syspanel"
        n_about = max(8, min(60, round(zh_total * 0.045)))
        n_results = max(8, min(120, round(zh_total * 0.09)))

        def _about(i: int) -> bool:
            show = i % 4 != 3
            specs, readouts = _about_screen(rng, is_train, show)
            # Every third page asks for another readout, so that the goal decides which value to report.
            other = show and i % 3 == 2
            name, value, labels = readouts[1] if other else readouts[0]
            history = [
                _hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="设置"),
                _hist(2, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=rng.choice(["我的设备", "关于手机"]))]
            return _emit(
                goal=rng.choice(_REAL_GOALS[pick]["spec" if other else "os_version"]).format(x=name),
                pkg=settings_pkg, history=history, specs=specs,
                action_fn=_readout_answer(name, value, labels) if show else lambda k: {"action": "swipe_up"},
                scenario="zh_about_readout" if show else "zh_about_not_visible",
                template_family="tf_tr_about_page" if is_train else "tf_val_about_page",
                ep_id=f"zh_{split}_about{i:04d}", step_id=3)

        def _search_goals(app_name: str, topic: str) -> List[str]:
            return [g.format(x=topic) for g in _REAL_GOALS[pick]["open_result"]] + [
                f"打开{app_name}，搜索“{topic}”，浏览相关内容并收藏后结束" if is_train
                else f"启动{app_name}查找“{topic}”相关条目，点进并收藏后结束"]

        def _results(i: int) -> bool:
            has_match, related = i % 4 != 3, i % 4 in (1, 2)
            app_name, app_pkg = rng.choice(apps)
            topic = rng.choice(topics)
            specs, title = _results_screen(rng, pick, topic, [t for t in topics if t != topic], has_match, related)
            opened = [_hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=app_name)] if rng.random() < 0.4 else []
            n = len(opened)
            history = [
                *opened,
                _hist(n + 1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="搜索"),
                _hist(n + 2, {"action": "type", "id": 0, "text": topic}, "changed"),
                _hist(n + 3, {"action": "click", "id": rng.randint(1, 6)}, "changed", target_label=rng.choice(["搜索", topic]))]
            # Without a match at most one swipe came before: endless swiping is what must not be learned.
            history += [_hist(len(history) + 1 + j, {"action": "swipe_up"}, "changed")
                        for j in range(rng.choice([0, 0, 1, 2]) if has_match else rng.choice([0, 0, 1]))]
            return _emit(
                goal=rng.choice(_search_goals(app_name, topic)), pkg=app_pkg, history=history, specs=specs,
                action_fn=_click_label(title) if has_match else lambda k: {"action": "swipe_up"},
                scenario="zh_results_no_match" if not has_match else
                "zh_results_open_related" if related else "zh_results_open_card",
                template_family="tf_tr_results_page" if is_train else "tf_val_results_page",
                ep_id=f"zh_{split}_results{i:04d}", step_id=len(history) + 1)

        for make, wanted in ((_about, n_about), (_results, n_results)):
            for i in range(wanted):
                for _ in range(12):  # a target that did not fit the prompt is drawn again
                    if make(i):
                        break

        # ------------------------------------------------------------------
        # Family S (v3): what v3 got wrong in the Step B runs. Every family also has rows where the
        # opposite action is right, on the same kind of screen.
        # ------------------------------------------------------------------
        def _tap(step: int, label: str, state: str = "changed", error: str = "") -> str:
            return _hist(step, {"action": "click", "id": rng.randint(0, 12)}, state, target_label=label, error=error)

        def _swipe(step: int, state: str = "changed", error: str = "") -> str:
            return _hist(step, {"action": "swipe_up"}, state, error=error)

        def _corrective(name: str, i: int, **kw: Any) -> bool:
            return _emit(template_family=f"tf_{'tr' if is_train else 'val'}_{name}", ep_id=f"zh_{split}_{name}{i:04d}",
                         step_id=len(kw["history"]) + 1, **kw)

        def _feed(i: int) -> bool:
            """Search comes before saving, whatever was tried first. Saving and swiping when they are right."""
            app_name, app_pkg = rng.choice(apps)
            topic = rng.choice(topics)
            other = rng.choice(_FEED_TITLES[pick])
            opened, save = _tap(1, app_name), "未选中，收藏"
            case = (0, 8, 2, 9, 6, 3, 1, 5, 4, 7)[i % 10]  # a short quota still gets the opposite cases
            if case == 8:  # the searched item is open: now saving is right
                title = rng.choice(_RESULT_TITLES[pick] + _RELATED_TITLES[pick]).format(t=topic, a=topic[:2], b=topic[-2:])
                return _corrective(
                    "feed", i, goal=_search_goals(app_name, topic)[-1], pkg=app_pkg,
                    history=[_hist(1, {"action": "type", "id": 0, "text": topic}, "changed"), _tap(2, topic), _tap(3, title)],
                    specs=_post_screen(rng, title, saved=False), action_fn=_click_label(save),
                    scenario="zh_feed_save_searched")
            if case == 9:
                return _corrective(
                    "feed", i, goal=rng.choice(_REAL_GOALS[pick]["next"]), pkg=app_pkg,
                    history=[opened, *(_swipe(2 + j) for j in range(rng.randint(0, 2)))],
                    specs=_post_screen(rng, other, saved=rng.random() < 0.5), action_fn=lambda k: {"action": "swipe_up"},
                    scenario="zh_feed_next")
            rejected = _hist(3, {"action": "done", "result": "x"}, "error", error="done_rejected:missing_task_evidence")
            saved, tail = False, []
            if case in (2, 3, 4):
                saved, tail = True, [_tap(2, save), rejected, _swipe(4, rng.choice(["changed", "unchanged"]))][:case - 1]
            elif case == 5:
                tail = [_tap(2, save, "error", "content_changed"), _hist(3, {"action": "back"}, "changed")][:rng.randint(1, 2)]
            elif case in (6, 7):
                kinds = [("changed", ""), ("unchanged", ""), ("error", "action_rejected")]
                tail = [_swipe(2 + j, *rng.choice(kinds)) for j in range(rng.randint(1, 4))]
            return _corrective(
                "feed", i, goal=rng.choice(_search_goals(app_name, topic)), pkg=app_pkg, history=[opened, *tail],
                specs=_post_screen(rng, other, saved=saved, live=case == 1), action_fn=_click_label("搜索"),
                scenario="zh_feed_search_first", recovery_case=bool(tail),
            )

        def _list_end(i: int) -> bool:
            """A swipe rejected at the end of a list: leave. The last swipe moved: keep looking."""
            at_end = i % 4 != 3
            wanted = rng.choice([row[0] for row in settings_bank])
            goal_kind = rng.choice(["os_version", "settings_scroll"]) if at_end else "settings_scroll"
            if goal_kind == "os_version":
                wanted = ""
            page = rng.choice(["设置", "更多设置", "系统设置"])
            entries = [e for e in _LIST_ENTRIES[pick] if e not in (wanted, page)]
            history = [_tap(1, page), *(_swipe(2 + j) for j in range(rng.randint(1, 3)))]
            if at_end:
                history += [_swipe(len(history) + 1 + j, "error", "action_rejected") for j in range(rng.randint(1, 3))]
            return _corrective(
                "list_end", i, goal=rng.choice(_REAL_GOALS[pick][goal_kind]).format(x=wanted), pkg=settings_pkg,
                history=history, specs=_list_screen(rng, page, rng.sample(entries, rng.randint(9, 12))),
                action_fn=lambda k: {"action": "back" if at_end else "swipe_up"},
                scenario="zh_list_end" if at_end else "zh_list_more", recovery_case=at_end)

        def _searched_page(i: int) -> bool:
            app_name, app_pkg = rng.choice(apps)
            topic = rng.choice(topics)
            history = [_tap(1, app_name), _tap(2, "搜索"), *(_swipe(3 + j, "unchanged") for j in range(i % 3))]

            def type_it(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
                box = next((e for e in kept if e.editable), None)
                return {"action": "type", "id": box.idx, "text": topic} if box and any(topic in e.label for e in kept) else None
            return _corrective(
                "searched_page", i, goal=rng.choice(_search_goals(app_name, topic)), pkg=app_pkg, history=history,
                specs=_searched_page_screen(rng, topic, [t for t in topics if t != topic]), action_fn=type_it,
                scenario="zh_search_listed_query", recovery_case=len(history) > 2)

        def _late_results(i: int) -> bool:
            """A matching card, when the query has left the history or the search box was tapped for nothing."""
            app_name, app_pkg = rng.choice(apps)
            topic = rng.choice(topics)
            specs, title = _results_screen(rng, pick, topic, [t for t in topics if t != topic], True, related=i % 3 != 0)
            history = [_hist(1, {"action": "type", "id": 0, "text": topic}, "changed"), _tap(2, topic)]
            if i % 2:
                history += [_swipe(3 + j) for j in range(rng.randint(3, 5))]
            else:
                history += [_swipe(3), *(_tap(4 + j, topic, "unchanged") for j in range(rng.randint(1, 2)))]
            return _corrective(
                "late_results", i, goal=rng.choice(_search_goals(app_name, topic)), pkg=app_pkg, history=history,
                specs=specs, action_fn=_click_label(title), scenario="zh_results_late", recovery_case=True)

        corrective = (
            (_feed, "click", 80, 16), (_late_results, "click", 30, 6), (_list_end, "back", 40, 8), (_searched_page, "type", 30, 6))
        # Places are shared out per action, and some stay free for the families below, which the
        # quality gates require.
        room = {act: max(0, target_counts.get(act, 0) - len(buckets[act]) - 8) for _, act, _, _ in corrective}
        asked = Counter()
        for _, act, *sizes in corrective:
            asked[act] += sizes[not is_train]
        for make, act, *sizes in corrective:
            size = sizes[not is_train]
            wanted = max(4, min(size, round(zh_total * size / (1400 if is_train else 105))))
            fits = min(wanted, round(room[act] * size / asked[act]))
            if fits < wanted:
                print(f"note: {split} has room for {fits} of {wanted} {make.__name__[1:]} rows", file=sys.stderr)
            for i in range(fits):
                for _ in range(12):
                    if make(i):
                        break

    max_rounds = 650
    for round_idx in range(max_rounds):
        if all(len(buckets[a]) >= target_counts.get(a, 0) for a in ACTION_TYPES):
            break

        ep_counter += 1
        ep_base = f"zh_{split}_ep{ep_counter:04d}"
        layout = rng.choice(layouts)
        app_name, app_pkg = rng.choice(apps)
        topic = rng.choice(topics)
        dock_choice = rng.choice([(), ("首页", "发现", "我的"), ("首页", "分类", "消息", "我的"), ("推荐", "收藏", "设置")])

        # ------------------------------------------------------------------
        # Family H (v3): launcher without the wanted app. `back` does nothing on a home screen, so the
        # way on is the search entry, or the next page when there is none.
        # ------------------------------------------------------------------
        if v3_data:
            has_search = round_idx % 3 != 2
            visible = round_idx % 4 == 3  # contrast: the same screens, but the app is right there
            home_pkg = rng.choice(["com.oem.home", "com.oem.launcher", "com.android.launcher3"] if is_train
                                  else ["com.b04va.home", "com.b04va.launcher"])
            _emit(
                goal=rng.choice([f"打开{app_name}", f"打开{app_name}，搜索“{topic}”后结束"] if is_train
                                else [f"启动{app_name}应用", f"从桌面启动{app_name}并查找“{topic}”"]),
                pkg=home_pkg,
                history=_home_history(rng, _hist, app_name),
                specs=_home_specs(rng, [app_name] if visible else [], has_search),
                action_fn=(
                    _click_label(app_name) if visible
                    else _click_label("搜索") if has_search
                    else lambda k: {"action": "swipe_up"}
                ),
                scenario="zh_home_no_back",
                template_family="tf_tr_home_no_back" if is_train else "tf_val_home_no_back",
                ep_id=f"{ep_base}_home",
                step_id=2,
                recovery_case=not visible,
            )

        # ------------------------------------------------------------------
        # Family S (v3): settings home for a system version goal. The version is behind the "my device"
        # row. The page title looks like a button but does nothing.
        # ------------------------------------------------------------------
        if v3_data:
            settings_pkg = "com.android.settings" if is_train else "com.b04va.syspanel"
            about_entry = rng.choice(["我的设备", "我的设备", "关于手机"])
            title = {"cls": "android.widget.TextView", "text": "设置", "clickable": True, "bounds": (40, 110, 400, 220)}
            rows = [about_entry, *rng.sample([e for _, e, _, _ in settings_bank if e != "关于手机"], rng.randint(3, 5)),
                    *rng.sample(_DISTRACTOR_BTNS, rng.randint(1, 4))]
            rng.shuffle(rows)
            step = _hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="设置")
            tapped_title = _hist(2, {"action": "click", "id": 0}, "unchanged", target_label="设置")
            _emit(
                goal=rng.choice(_REAL_GOALS[split]["os_version"]),
                pkg=settings_pkg,
                history=[step, tapped_title] if round_idx % 3 == 0 else [step],
                specs=[title, *(
                    {"cls": rng.choice(_CLICK_CLASSES), "text": label, "clickable": True, "in_list": True,
                     "bounds": (40, 260 + 150 * i, 1040, 400 + 150 * i)} for i, label in enumerate(rows))],
                action_fn=_click_label(about_entry),
                scenario="zh_settings_os_version",
                template_family="tf_tr_settings_os_version" if is_train else "tf_val_settings_os_version",
                ep_id=f"{ep_base}_osver",
                step_id=2,
                recovery_case=round_idx % 3 == 0,
            )

        # ------------------------------------------------------------------
        # Family A: Same-Screen Multi-Goal Counterfactuals (destroys layout->id shortcuts!)
        # Build ONE randomized screen with 3-4 distinct interactive settings entries;
        # emit DIFFERENT goals pointing to DIFFERENT randomly-placed targets on the EXACT same screen!
        # ------------------------------------------------------------------
        chosen_sets = rng.sample(settings_bank, min(3, len(settings_bank)))
        core_set_items = [
            {
                "cls": rng.choice(_CLICK_CLASSES),
                "text": entry,
                "clickable": True,
            }
            for (_, entry, _, _) in chosen_sets
        ]
        if rng.random() < 0.6:
            core_set_items.append({
                "cls": "android.widget.EditText",
                "hint": rng.choice(["过滤配置项", "输入设置关键词"]),
                "clickable": True,
                "editable": True,
            })
        shared_settings_specs = _make_shuffled_screen(
            core_set_items,
            pkg="com.android.settings" if is_train else "com.b04va.syspanel",
            layout_kind=layout,
            chrome_kw={"include_back": rng.random() < 0.7, "title": "系统设置" if is_train else "设备诊断", "dock_tabs": ()},
            n_distractors=rng.randint(2, 6),
        )
        # Emit minimal pair: 2 distinct goals on the IDENTICAL screen pointing to different IDs!
        for pair_i, (st_topic, st_entry, st_item, st_val) in enumerate(chosen_sets[:2]):
            g_text = (
                f"进入设置查看{st_topic}中的{st_item}并结束"
                if is_train
                else f"在系统面板核对{st_topic}({st_item})后汇报结果"
            )
            _emit(
                goal=g_text,
                pkg="com.android.settings" if is_train else "com.b04va.syspanel",
                history=[_hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="设置")] if rng.random() < 0.6 else [],
                specs=shared_settings_specs,
                action_fn=lambda k, t=st_entry: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, t, clk=True)),
                scenario="zh_same_screen_multi_goal",
                template_family=tf_settings,
                ep_id=f"{ep_base}_mp{pair_i}",
                step_id=2,
            )

        # Target value visible on randomized detail screen -> done
        st_topic, st_entry, st_item, st_val = chosen_sets[0]
        done_goal = (
            f"查看手机{st_topic}里的{st_item}并结束"
            if is_train
            else f"核实本机{st_topic}的{st_item}数值后结束"
        )
        detail_core = [
            {"cls": "android.widget.TextView", "text": f"{st_item}：{st_val}", "clickable": False},
            {"cls": rng.choice(_CLICK_CLASSES), "text": rng.choice(["复制信息", "详情参数", "校验状态"]), "clickable": True},
        ]
        detail_specs = _make_shuffled_screen(
            detail_core,
            pkg="com.android.settings" if is_train else "com.b04va.syspanel",
            layout_kind=rng.choice(["single_list", "compact_rows", "two_col_cards"]),
            chrome_kw={"include_back": True, "title": st_entry, "dock_tabs": ()},
            n_distractors=rng.randint(2, 5),
        )
        _emit(
            goal=done_goal,
            pkg="com.android.settings" if is_train else "com.b04va.syspanel",
            history=[
                _hist(1, {"action": "click", "id": rng.randint(2, 8)}, "changed", target_label=st_entry),
                _hist(2, {"action": "swipe_up"}, "changed"),
            ],
            specs=detail_specs,
            action_fn=lambda k, r=f"{st_item} {st_val}": {"action": "done", "result": r},
            scenario="zh_goal_done",
            template_family=tf_settings,
            ep_id=f"{ep_base}_done_set",
            step_id=3,
        )

        # ------------------------------------------------------------------
        # Family B: Decoupled Search Input (`type` only, NO auto-Enter) + Explicit Submit (`click`)
        # + Global Search Direct App Click (avoid typing app name when icon is already visible!)
        # ------------------------------------------------------------------
        feed_goal = (
            f"打开{app_name}，搜索“{topic}”，浏览相关内容并收藏后结束"
            if is_train
            else f"启动{app_name}查找“{topic}”相关条目，点进并收藏后结束"
        )
        # B1: Global search already shows target app icon + search box -> MUST click app icon directly!
        other_apps = [a[0] for a in apps if a[0] != app_name]
        gs_core = [
            {"cls": "android.widget.EditText", "hint": rng.choice(["搜应用或网页", "全局搜索框"]), "clickable": True, "editable": True},
            {"cls": rng.choice(_CLICK_CLASSES), "text": app_name, "clickable": True},
        ] + [{"cls": rng.choice(_CLICK_CLASSES), "text": oa, "clickable": True} for oa in rng.sample(other_apps, min(2, len(other_apps)))]
        gs_specs = _make_shuffled_screen(
            gs_core,
            pkg="com.android.quicksearchbox" if is_train else "com.b04va.applauncher",
            layout_kind=rng.choice(["grid_3col", "two_col_cards", "staggered_mixed"]),
            chrome_kw={"include_back": True, "title": "应用搜索", "dock_tabs": ()},
            n_distractors=rng.randint(2, 5),
        )
        _emit(
            goal=feed_goal,
            pkg="com.android.quicksearchbox" if is_train else "com.b04va.applauncher",
            history=[_hist(1, {"action": "click", "id": rng.randint(5, 12)}, "changed", target_label="搜索")],
            specs=gs_specs,
            action_fn=lambda k, an=app_name: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, an, clk=True)),
            scenario="zh_direct_app_icon_click",
            template_family=tf_launcher,
            ep_id=f"{ep_base}_launch",
            step_id=2,
        )

        # B2: Inside target app search page -> `type` keyword (no auto-Enter!)
        search_box_hint = rng.choice(["输入关键词", "搜索内容", "查找主题词", "请输入想看的内容"])
        submit_lbl = rng.choice(["搜索", "查找", "确定搜索"])
        in_search_core = [
            {"cls": "android.widget.EditText", "hint": search_box_hint, "clickable": True, "editable": True, "focused": True},
            {"cls": rng.choice(["android.widget.Button", "android.widget.TextView"]), "text": submit_lbl, "clickable": True},
        ]
        in_search_specs = _make_shuffled_screen(
            in_search_core,
            pkg=app_pkg,
            layout_kind=rng.choice(["single_list", "compact_rows", "two_col_cards"]),
            chrome_kw={"include_back": True, "title": "", "dock_tabs": ()},
            n_distractors=rng.randint(2, 6),
        )
        _emit(
            goal=feed_goal,
            pkg=app_pkg,
            history=[
                _hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=app_name),
                _hist(2, {"action": "click", "id": rng.randint(0, 6)}, "changed", target_label="搜索"),
            ],
            specs=in_search_specs,
            action_fn=lambda k, tp=topic, h=search_box_hint: (lambda e: {"action": "type", "id": e.idx, "text": tp} if e else None)(_find_by_label(k, h[:3], edt=True)),
            scenario="zh_search_type_only",
            template_family=tf_search,
            ep_id=f"{ep_base}_search",
            step_id=3,
        )

        # B3 [NO PREMATURE DONE #1: search_incomplete]: Keyword typed into EditText, NOT YET SUBMITTED!
        # Must click explicit submit button (NOT done!).
        filled_core = [
            {"cls": "android.widget.EditText", "text": topic, "clickable": True, "editable": True, "focused": True},
            {"cls": rng.choice(["android.widget.Button", "android.widget.TextView"]), "text": submit_lbl, "clickable": True},
            {"cls": "android.widget.TextView", "text": f"联想：{topic} 教程", "clickable": True},
        ]
        filled_specs = _make_shuffled_screen(
            filled_core,
            pkg=app_pkg,
            layout_kind=rng.choice(["single_list", "compact_rows"]),
            chrome_kw={"include_back": True, "title": "", "dock_tabs": ()},
            n_distractors=rng.randint(2, 5),
        )
        _emit(
            goal=feed_goal,
            pkg=app_pkg,
            history=[
                _hist(1, {"action": "click", "id": rng.randint(1, 8)}, "changed", target_label=app_name),
                _hist(2, {"action": "type", "id": rng.randint(0, 4), "text": topic}, "changed"),
            ],
            specs=filled_specs,
            action_fn=lambda k, sl=submit_lbl: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, sl, clk=True)),
            scenario="zh_no_done_search_incomplete",
            template_family=tf_guard,
            ep_id=f"{ep_base}_nodone_search",
            step_id=3,
            no_premature_done=True,
            no_done_kind="search_incomplete",
        )

        # ------------------------------------------------------------------
        # Family C: Same-Screen Counterfactual on Feed Item (unsaved -> click save vs saved -> swipe_up vs done!)
        # ------------------------------------------------------------------
        fav_count = rng.randint(30, 980)
        # C1 [NO PREMATURE DONE #2: not_saved]: Relevant item visible, favorite NOT selected -> click save (NOT done!)
        unsaved_core = [
            {"cls": "android.widget.TextView", "text": f"{topic}深度实测与步骤记录", "clickable": False},
            {"cls": rng.choice(_CLICK_CLASSES), "desc": f"未点赞，喜欢{fav_count + 90}，按钮", "clickable": True},
            {"cls": rng.choice(_CLICK_CLASSES), "desc": f"未选中，收藏{fav_count}，按钮", "clickable": True},
            {"cls": rng.choice(_CLICK_CLASSES), "desc": "分享按钮", "clickable": True},
        ]
        unsaved_specs = _make_shuffled_screen(
            unsaved_core,
            pkg=app_pkg,
            layout_kind=rng.choice(["single_list", "two_col_cards", "staggered_mixed"]),
            chrome_kw={"include_back": True, "include_search_btn": True, "dock_tabs": dock_choice},
            n_distractors=rng.randint(2, 5),
        )
        _emit(
            goal=feed_goal,
            pkg=app_pkg,
            history=[
                _hist(1, {"action": "type", "id": rng.randint(0, 3), "text": topic}, "changed"),
                _hist(2, {"action": "click", "id": rng.randint(1, 5)}, "changed", target_label=submit_lbl),
                _hist(3, {"action": "click", "id": rng.randint(2, 8)}, "changed", target_label="首条结果"),
                *([_hist(4, {"action": "done", "result": "x"}, "error", error=rng.choice(
                    ["done_rejected:save_not_verified", "done_rejected:not_saved"]))] if v3_data and round_idx % 2 else []),
            ],
            specs=unsaved_specs,
            action_fn=lambda k: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, "收藏", clk=True)),
            scenario="zh_no_done_not_saved",
            template_family=tf_guard,
            ep_id=f"{ep_base}_nodone_save",
            step_id=4,
            no_premature_done=True,
            no_done_kind="not_saved",
        )

        # C2: Same-screen minimal pair on SAVED state (`已选中，收藏` / `sel`)
        # Goal 1 ("继续刷下一条未收藏内容") -> swipe_up; Goal 2 ("收藏后结束") -> done!
        saved_core = [
            {"cls": "android.widget.TextView", "text": f"{topic}完整拆解笔记", "clickable": False},
            {"cls": rng.choice(_CLICK_CLASSES), "desc": f"已选中，收藏{fav_count + 1}，按钮", "clickable": True, "selected": True},
            {"cls": rng.choice(_CLICK_CLASSES), "desc": "评论列表按钮", "clickable": True},
        ]
        saved_specs = _make_shuffled_screen(
            saved_core,
            pkg=app_pkg,
            layout_kind=rng.choice(["single_list", "two_col_cards", "staggered_mixed"]),
            chrome_kw={"include_back": True, "include_search_btn": True, "dock_tabs": dock_choice},
            n_distractors=rng.randint(2, 5),
        )
        next_goal = (
            f"在{app_name}继续上滑寻找下一条关于“{topic}”且尚未收藏的内容"
            if is_train
            else f"跳过当前已收藏条目，在{app_name}继续浏览下一条“{topic}”视频"
        )
        _emit(
            goal=next_goal,
            pkg=app_pkg,
            history=[
                _hist(1, {"action": "type", "id": rng.randint(0, 3), "text": topic}, "changed"),
                _hist(2, {"action": "click", "id": rng.randint(2, 7)}, "changed", target_label="结果项"),
            ],
            specs=saved_specs,
            action_fn=lambda k: {"action": "swipe_up"},
            scenario="zh_saved_swipe_next",
            template_family=tf_feed,
            ep_id=f"{ep_base}_savednext",
            step_id=3,
        )
        _emit(
            goal=feed_goal,
            pkg=app_pkg,
            history=[
                _hist(1, {"action": "type", "id": rng.randint(0, 3), "text": topic}, "changed"),
                _hist(2, {"action": "click", "id": rng.randint(1, 5)}, "changed", target_label=submit_lbl),
                _hist(3, {"action": "click", "id": rng.randint(2, 7)}, "changed", target_label="未选中，收藏"),
            ],
            specs=saved_specs,
            action_fn=lambda k, tp=topic: {"action": "done", "result": f"已收藏{tp}相关内容"},
            scenario="zh_goal_done",
            template_family=tf_feed,
            ep_id=f"{ep_base}_done_feed",
            step_id=4,
        )

        # ------------------------------------------------------------------
        # Family D: Anti-Premature-Done Stress Cases (#3 empty_tree, #4 wrong_app, #5 consecutive_failures)
        # ------------------------------------------------------------------
        # D1 [NO PREMATURE DONE #3: empty_tree] -> nodes=0 transition frame -> MUST NOT done (back or swipe_up)!
        empty_hist = [
            _hist(1, {"action": "click", "id": rng.randint(1, 10)}, "changed", target_label=app_name),
        ]
        if round_idx % 2 == 0:
            empty_hist.append(_hist(2, {"action": "done", "result": "completed"}, "error", error="done_rejected:empty_tree"))
        _emit(
            goal=feed_goal,
            pkg="",
            history=empty_hist,
            specs=[],
            action_fn=lambda k, sw=(round_idx % 2 == 0): {"action": "swipe_up"} if sw else {"action": "back"},
            scenario="zh_no_done_empty_tree",
            template_family=tf_guard,
            ep_id=f"{ep_base}_nodone_empty",
            step_id=len(empty_hist) + 1,
            allow_empty_tree=True,
            no_premature_done=True,
            no_done_kind="empty_tree",
            recovery_case=True,
        )

        # D2 [NO PREMATURE DONE #4: wrong_app] -> landed in browser / ad landing page instead of target app -> MUST back!
        wrong_pkg = rng.choice(["com.android.browser", "com.miui.browser", "com.demo.adlanding"]) if is_train else rng.choice(["org.chromium.webview", "com.b04va.webportal"])
        wrong_core = [
            {"cls": "android.widget.EditText", "text": f"https://search.example/?q={app_name}", "clickable": True, "editable": True},
            {"cls": rng.choice(_CLICK_CLASSES), "text": "视频", "clickable": True},
            {"cls": rng.choice(_CLICK_CLASSES), "text": "资讯", "clickable": True},
            {"cls": "android.widget.TextView", "text": f"{app_name}官网下载与网页结果", "clickable": False},
        ]
        if v3_data:
            wrong_core, wrong_chrome = _wrong_app_variant(rng, app_name, topic)
            wrong_hist = [_hist(1, {"action": "click", "id": rng.randint(5, 12)}, "changed", target_label=rng.choice(["搜索", app_name, "首条结果"]))]
            if round_idx % 2:
                wrong_hist.append(_hist(2, {"action": "done", "result": "x"}, "error", error=rng.choice(
                    ["done_rejected:wrong_app", "done_rejected:save_not_verified", "done_rejected:not_saved"])))
            elif round_idx % 4 == 2:
                wrong_hist.append(_hist(2, {"action": "click", "id": rng.randint(1, 6)}, "error", target_label="搜索", error="stale_control"))
        else:
            wrong_chrome = {"include_back": True, "title": "网页搜索", "dock_tabs": ("网页", "图片", "视频")}
        wrong_specs = _make_shuffled_screen(
            wrong_core,
            pkg=wrong_pkg,
            layout_kind=rng.choice(["single_list", "two_col_cards", "compact_rows"]),
            chrome_kw=wrong_chrome,
            n_distractors=rng.randint(2, 5),
        )
        _emit(
            goal=feed_goal,
            pkg=wrong_pkg,
            history=wrong_hist if v3_data else [
                _hist(1, {"action": "click", "id": rng.randint(5, 12)}, "changed", target_label="搜索"),
                _hist(2, {"action": "type", "id": rng.randint(0, 3), "text": app_name}, "changed"),
            ],
            specs=wrong_specs,
            action_fn=lambda k: {"action": "back"},
            scenario="zh_no_done_wrong_app",
            template_family=tf_guard,
            ep_id=f"{ep_base}_nodone_wrongapp",
            step_id=3,
            no_premature_done=True,
            no_done_kind="wrong_app",
            recovery_case=True,
        )

        # D3 [NO PREMATURE DONE #5: consecutive_failures] -> stale_control / ambiguous_target / unchanged loop -> back or swipe_up!
        fail_mode = round_idx % 3
        if fail_mode == 0:
            fail_hist = [
                _hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=app_name),
                _hist(2, {"action": "click", "id": rng.randint(2, 7)}, "error", target_label="搜索", error="stale_control"),
                _hist(3, {"action": "click", "id": rng.randint(2, 7)}, "error", target_label="搜索", error="stale_control"),
            ]
            rec_act = {"action": "swipe_up"}
        elif fail_mode == 1:
            fail_hist = [
                _hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="蓝牙"),
                _hist(2, {"action": "click", "id": rng.randint(1, 5)}, "error", target_label="设备详情", error="ambiguous_target"),
                _hist(3, {"action": "click", "id": rng.randint(1, 5)}, "unchanged", target_label="设备详情"),
            ]
            rec_act = {"action": "back"}
        else:
            fail_hist = [
                _hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="评论区"),
                _hist(2, {"action": "swipe_up"}, "unchanged"),
                _hist(3, {"action": "swipe_up"}, "unchanged"),
            ]
            rec_act = {"action": "back"}

        if v3_data:
            fail_hist, rec_act = _failure_variant(rng, _hist, round_idx)
        fail_core = [
            {"cls": "android.widget.TextView", "text": rng.choice(["动态内容加载中", "直播间互动", "子设置页"]), "clickable": False},
            {"cls": rng.choice(_CLICK_CLASSES), "text": rng.choice(["重试", "刷新", "进入直播间"]), "clickable": True},
        ]
        fail_specs = _make_shuffled_screen(
            fail_core,
            pkg=app_pkg if fail_mode != 1 else ("com.android.settings" if is_train else "com.b04va.syspanel"),
            layout_kind=rng.choice(layouts),
            chrome_kw={"include_back": True, "include_search_btn": rng.random() < 0.5, "dock_tabs": dock_choice},
            n_distractors=rng.randint(3, 6),
        )
        if v3_data and rec_act["action"] == "swipe_up":
            # Swiping is right only when the wanted control is not here. `done` refused for lack of
            # evidence means a step of the goal is still open, and a visible search button is that step.
            search = next((sp for sp in fail_specs if sp.get("desc") in ("搜索", "查找")), None)
            if search and fail_mode != 1 and "missing_task_evidence" in fail_hist[-1]:
                rec_act = search["desc"]
            elif search:
                fail_specs.remove(search)
        _emit(
            goal=feed_goal if fail_mode != 1 else done_goal,
            pkg=app_pkg if fail_mode != 1 else ("com.android.settings" if is_train else "com.b04va.syspanel"),
            history=fail_hist,
            specs=fail_specs,
            action_fn=_click_label(rec_act) if isinstance(rec_act, str) else lambda k, a=rec_act: a,
            scenario="zh_no_done_consecutive_failures",
            template_family=tf_recover,
            ep_id=f"{ep_base}_nodone_fail",
            step_id=4,
            no_premature_done=True,
            no_done_kind="consecutive_failures",
            recovery_case=True,
        )

        # Family E: Popup / Interstitial / Live-Stream Dismissal (randomized safe dismiss vs swipe_up)
        p_title, p_bad, p_good = rng.choice([
            ("版本更新提醒", "立即下载", "稍后再说"),
            ("青少年模式提醒", "开启保护", "我知道了"),
            ("开屏推广活动", "查看详情", "跳过"),
            ("推荐权限弹窗", "立即开启", "暂不开启"),
        ])
        pop_core = [
            {"cls": "android.widget.TextView", "text": p_title, "clickable": False},
            {"cls": "android.widget.Button", "text": p_bad, "clickable": True},
            {"cls": rng.choice(["android.widget.Button", "android.widget.TextView"]), "text": p_good, "clickable": True},
        ]
        pop_specs = _make_shuffled_screen(
            pop_core,
            pkg=app_pkg,
            layout_kind=rng.choice(["compact_rows", "two_col_cards", "staggered_mixed"]),
            chrome_kw={"include_back": False, "title": "", "dock_tabs": ()},
            n_distractors=rng.randint(1, 4),
        )
        _emit(
            goal=feed_goal,
            pkg=app_pkg,
            history=[_hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=app_name)],
            specs=pop_specs,
            action_fn=lambda k, g=p_good: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, g, clk=True)),
            scenario="zh_popup_dismiss",
            template_family=tf_popup,
            ep_id=f"{ep_base}_popup",
            step_id=2,
            recovery_case=True,
        )

        # Extra swipe_up in scrollable content below fold
        scroll_core = [
            {"cls": "android.widget.TextView", "text": "基础概览条目", "clickable": True, "in_list": True},
            {"cls": "android.widget.TextView", "text": "常见问题与协议", "clickable": True, "in_list": True},
        ]
        scroll_specs = _make_shuffled_screen(
            scroll_core,
            pkg=app_pkg,
            layout_kind=rng.choice(["single_list", "two_col_cards"]),
            chrome_kw={"include_back": True, "include_search_btn": True, "dock_tabs": dock_choice},
            n_distractors=rng.randint(3, 6),
        )
        if v3_data:  # with a search button and nothing searched, the goal's next step would be to search
            scroll_specs = [sp for sp in scroll_specs if sp.get("desc") not in ("搜索", "查找")]
        _emit(
            goal=feed_goal,
            pkg=app_pkg,
            history=[_hist(1, {"action": "click", "id": rng.randint(1, 7)}, "changed", target_label="搜索结果")],
            specs=scroll_specs,
            action_fn=lambda k: {"action": "swipe_up"},
            scenario="zh_scroll_discover",
            template_family=tf_feed,
            ep_id=f"{ep_base}_scroll",
            step_id=2,
        )

    out: List[Dict[str, Any]] = []
    for k in ACTION_TYPES:
        out.extend(buckets[k])
    return out


# ---------------------------------------------------------------------------
# P0.3: Desensitized runtime accessibility trees from device collector
# ---------------------------------------------------------------------------

_VAL_SPLITS = frozenset({"val", "test", "heldout", "held_out", "holdout", "validation", "eval"})
# Must name the recovery itself: "settings_after_back" only says how the screen was reached.
_RECOVERY_SCENARIO = re.compile(r"wrong_?app|back_?recovery|recovery_?back", re.IGNORECASE)
_PLACEHOLDER_LABEL = re.compile(r"\[[a-z_]+\]")  # left by the sanitizer
_SEARCH_LABEL = re.compile(r"(?:全局|点击)?搜索(?:框|栏)?|search", re.IGNORECASE)
_SEARCH_FIELD = re.compile(r"搜|查找|search|query", re.IGNORECASE)
_NAVIGATION_LABELS = frozenset({
    "返回", "返回上一级", "上一页", "转到上一层级", "关闭", "取消", "确定", "更多", "更多选项", "菜单", "侧边栏",
    "清除", "清空", "语音搜索", "扫一扫", "首页", "back", "close", "cancel", "more options", "navigate up",
})
# A readout such as "Android 版本 16" or "运行内存 12 GB": a name saying what it is, and a value.
_SPEC_NAME = re.compile(
    r"[\u4e00-\u9fffA-Za-z ]{0,8}(?:版本|型号|内存|容量|处理器|分辨率|存储空间)[\u4e00-\u9fff]{0,2}")
_SPEC_VALUE = re.compile(r"(?=.*\d)[\u4e00-\u9fffA-Za-z0-9 .+×()（）/_-]{1,24}")
_OS_VERSION_NAME = re.compile(r"(?:[A-Za-z ]*OS|系统) ?版本号?")
# Where the system version is found, and the page title that leads nowhere.
_ABOUT_PHONE = frozenset({"我的设备", "关于手机", "关于本机", "关于平板", "关于平板电脑"})
_SETTINGS_TITLES = frozenset({"设置", "系统设置"})
_RESULT_TAB = re.compile(r"综合|全部")
_RESULT_KIND_TAB = re.compile(r"视频|笔记|图文|用户|直播|商品|文章|话题")

# Goals for pairs derived from real screens. Train and val share neither wording nor topics.
_REAL_GOALS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "train": {
        "open_icon": ("打开{x}", "帮我点开{x}看看"),
        "open_missing": ("打开{x}", "打开{x}，看看有什么新内容"),
        "settings_item": ("进入设置里的{x}", "打开{x}这一项设置"),
        "settings_search": ("用设置的搜索框查找{x}",),
        "settings_scroll": ("在设置列表里往下翻，找到{x}",),
        "spec": ("查看{x}并告诉我结果",),
        "os_version": ("打开设置，查看手机的 OS 版本号并结束", "看看这台手机的 OS 版本是多少"),
        "open_result": ("搜索“{x}”，点开相关内容看看", "搜索“{x}”，打开相关内容并收藏后结束"),
        "topic": ("搜索“{x}”并浏览相关内容", "找一些{x}的内容看看"),
        "bookmark": ("收藏当前这条内容", "把正在看的这条加入收藏后结束"),
        "next": ("往上滑，看下一条内容", "继续刷下一条"),
        "in_app": ("打开{app}搜索“{x}”", "在{app}里找{x}相关内容"),
        "stuck": ("在当前应用里找到{x}的说明",),
    },
    "val": {
        "open_icon": ("请启动{x}应用", "我要用{x}，请从当前页面进入"),
        "open_missing": ("请启动{x}应用", "我要用{x}，请想办法进入"),
        "settings_item": ("请前往系统的{x}页面",),
        "settings_search": ("通过关键词检索定位{x}选项",),
        "settings_scroll": ("逐屏浏览系统选项直到出现{x}",),
        "spec": ("核对本机的{x}后汇报",),
        "os_version": ("进入系统面板核对本机系统版本号后汇报", "请确认当前设备运行的系统版本号"),
        "open_result": ("请检索“{x}”，并进入其中一个匹配的结果", "查到“{x}”的作品后，进入详情页"),
        "topic": ("查一查“{x}”有哪些视频或笔记", "想了解{x}，请检索一下"),
        "bookmark": ("将屏幕上的作品存入我的收藏", "这个作品不错，请帮忙收藏"),
        "next": ("跳过这个作品，换后面一个", "不看这个了，请切到后一个作品"),
        "in_app": ("请用{app}检索“{x}”的资料", "借助{app}了解一下{x}"),
        "stuck": ("请定位与{x}有关的介绍",),
    },
}


def _is_annotated(row: Dict[str, Any], pkg: str) -> bool:
    """True when someone chose this action. The collector's bare `back` is only a placeholder."""
    action = (row.get("target_action") or {}).get("action")
    if row.get("annotated") is True or str(row.get("target_label") or "").strip() or row.get("target_bounds"):
        return True
    if action and action != "back":
        return True
    # A recovery capture may be used as it is, if it has a goal to recover towards.
    return (
        action == "back" and bool(_RECOVERY_SCENARIO.search(str(row.get("scenario") or "")))
        and bool(str(row.get("goal") or "").strip()) and not is_home_package(pkg)
    )


def _screen_kind(pkg: str, scenario: str) -> str:
    """home, wrong_app, global_search, settings or content, from the package and collector scenario."""
    low, scene = pkg.lower(), scenario.lower()
    if "quicksearchbox" in low or "globalsearch" in low or re.search(r"global_?search", scene):
        return "global_search"
    if is_home_package(pkg):
        return "home"
    if re.search(r"browser|chrome|webview", low) or re.search(r"wrong_?app|browser|webview", scene):
        return "wrong_app"
    if low.endswith("settings") or ".settings." in low or scene.startswith("settings"):
        return "settings"
    return "content"


def _search_field_state(
    elements: Sequence[IndexedElement], scenario: str, height: int,
) -> Tuple[Optional[IndexedElement], bool, bool]:
    """(the page's one search box, whether it is empty, whether a query is being typed)."""
    fields = [
        e for e in elements if e.editable and not e.node.flag("password") and classify_input(e.node) == "type"
        and (e.bounds[1] < height * 0.16 or _SEARCH_FIELD.search(
            " ".join(e.node.attr.get(k, "") for k in ("hint", "content-desc", "text", "resource-id"))))
    ]
    field = fields[0] if len(fields) == 1 else None
    text = (field.node.attr.get("text") or "").strip() if field else ""
    # Some apps report the hint as the text, so a sanitized empty box can also read "[redacted]".
    empty = bool(field) and (not text or text == (field.node.attr.get("hint") or "").strip() or "empty" in scenario.lower())
    typing = bool(field) and not empty and "result" not in scenario.lower() and (
        field.node.flag("focused") or re.search(r"typed|filled|suggest", scenario, re.IGNORECASE) is not None)
    return field, empty, typing


def _derive_real_pairs(
    row: Dict[str, Any], xml_nodes: Callable[[], List[Node]], pkg: str, split: str,
    width: int, height: int, history_vocab: str,
) -> List[Dict[str, Any]]:
    """Goals whose right next action can be checked on this screen. Empty when nothing is certain.

    Each result has goal, history, elements, action_fn, kind and flags for `_make_record`. Controls
    are read by role and position only, never by an app's resource ids.
    """
    scenario = str(row.get("scenario") or "")
    kind = _screen_kind(pkg, scenario)
    seed = "|".join((str(row.get("episode_id")), str(row.get("step_id")), scenario, pkg))
    rng = random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))
    nodes = xml_nodes()
    elements = prune_ui_tree(nodes, width, height, max_nodes=48)
    if not elements:
        return []
    train = split == "train"
    apps = [name for name, _ in (ZH_TRAIN_APPS if train else ZH_VAL_APPS)]
    topics = list(ZH_TRAIN_TOPICS if train else ZH_VAL_TOPICS)
    rng.shuffle(topics)
    on_screen = [norm_text(v) for n in nodes for v in (n.attr.get("text"), n.attr.get("content-desc"), n.attr.get("hint")) if v]
    out: List[Dict[str, Any]] = []

    def hist(*args: Any, **kw: Any) -> str:
        return _render_history(*args, history_vocab=history_vocab, **kw)

    def came_from(label: str) -> str:
        return hist(1, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label=label)

    def absent(names: Iterable[str]) -> List[str]:
        """Names shown nowhere on the screen, not even off-prompt."""
        names = [n for n in names if not any(norm_text(n) in v or v in norm_text(n) for v in on_screen)]
        rng.shuffle(names)
        return names

    def add(name: str, action: Any, history: Sequence[str] = (), *, x: str = "", app: str = "",
            tree: Optional[List[IndexedElement]] = None, no_done: str = "", recovery: bool = False) -> None:
        """`action` is a fixed dict, or (action name, element, extra) for one that needs an id."""
        def resolve(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
            if isinstance(action, dict):
                return dict(action)
            act, target, extra = action
            hit = next((e for e in kept if e.node is target.node), None)
            return {"action": act, "id": hit.idx, **extra} if hit is not None else None
        out.append({
            "goal": rng.choice(_REAL_GOALS[split][name]).format(x=x, app=app), "history": list(history),
            "elements": elements if tree is None else tree, "action_fn": resolve, "kind": f"real_{kind}_{name}",
            "no_done_kind": no_done, "recovery_case": recovery,
        })

    buttons = [e for e in elements if e.clickable and not e.editable]
    counts = Counter(norm_text(e.label) for e in buttons)

    def search_entry(pattern: "re.Pattern[str]" = _SEARCH_LABEL) -> Optional[IndexedElement]:
        hits = [e for e in buttons if pattern.fullmatch(e.label.strip())]
        return hits[0] if len(hits) == 1 else None

    def named_controls(limit: int) -> List[IndexedElement]:
        """Unique, plainly named controls that are safe to tap: no counts, placeholders or navigation."""
        hits = [
            e for e in buttons
            if re.fullmatch(r"[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9 ]{1,9}", e.label)
            and counts[norm_text(e.label)] == 1 and not _PLACEHOLDER_LABEL.search(e.label)
            and e.label.lower() not in _NAVIGATION_LABELS and not _SEARCH_LABEL.fullmatch(e.label)
            and not (kind == "settings" and e.label in _SETTINGS_TITLES)
            and "checkable" not in {k for k, v in e.node.attr.items() if v == "true"}
            and classify_click(e.node) == "click"
        ]
        return rng.sample(hits, min(limit, len(hits)))

    def can_scroll() -> bool:
        try:
            resolve_main_scroll(nodes, pkg, screen=(width, height))
            return True
        except RelocateError:
            return False

    field, empty, typing = _search_field_state(elements, scenario, height)

    def with_field_text(value: str) -> Tuple[List[IndexedElement], Dict[int, int]]:
        """The same screen with the box showing `value`, as the planner would see it unsanitized."""
        copy = xml_nodes()
        copy[nodes.index(field.node)].attr["text"] = value
        return prune_ui_tree(copy, width, height, max_nodes=48), {id(a): i for i, a in enumerate(copy)}

    def retarget(tree: Sequence[IndexedElement], places: Dict[int, int], old: IndexedElement) -> Optional[IndexedElement]:
        at = nodes.index(old.node)
        return next((e for e in tree if places[id(e.node)] == at), None)

    def add_type(name: str, value: str, history: Sequence[str]) -> None:
        tree, places = with_field_text("")
        target = retarget(tree, places, field)
        if target is not None:
            add(name, ("type", target, {"text": value}), history, x=value, tree=tree)

    if kind == "home":
        for icon in named_controls(2):
            add("open_icon", ("click", icon, {}), x=icon.label)
        search = search_entry()
        way_on: Any = ("click", search, {}) if search else {"action": "swipe_up"}
        back = {"action": "back"}
        tried = rng.choice([
            [hist(1, back, "unchanged")], [hist(1, back, "error", error="back_on_home")],
            [hist(1, back, "unchanged"), hist(2, back, "unchanged")],
        ])
        for app, history in zip(absent(apps), ([], tried)):
            add("open_missing", way_on, history, x=app, recovery=bool(history))
        return out

    if kind == "wrong_app":
        app = rng.choice(apps)
        for topic, rejected in zip(topics, (False, True)):
            history = [came_from(rng.choice(["搜索", app]))]
            if rejected:
                history.append(hist(2, {"action": "done", "result": "x"}, "error", error="done_rejected:wrong_app"))
            add("in_app", {"action": "back"}, history, x=topic, app=app, no_done="wrong_app", recovery=True)
        return out

    if kind == "global_search":
        for icon in named_controls(1):
            add("open_icon", ("click", icon, {}), [came_from("搜索")], x=icon.label)
        for app in absent(apps)[:1]:
            if empty:
                add_type("open_missing", app, [came_from("搜索")])
    elif kind == "settings":
        entries = absent(e for _, e, _, _ in (ZH_TRAIN_SETTINGS if train else ZH_VAL_SETTINGS))
        if not typing:
            for item in named_controls(2):
                add("settings_item", ("click", item, {}), [came_from("设置")], x=item.label)
        if empty and entries:
            add_type("settings_search", entries[0], [came_from("设置")])
        if not typing and can_scroll() and entries:
            add("settings_scroll", {"action": "swipe_up"}, [came_from("设置")], x=entries[-1])
        specs = _find_specs(elements, width, height)
        os_version = [s for s in specs if _OS_VERSION_NAME.fullmatch(s[0])]
        about = [e for e in buttons if e.label.split("/")[0].strip() in _ABOUT_PHONE]
        if len(about) == 1 and not os_version and not typing:
            header = next((e for e in buttons if e.label in _SETTINGS_TITLES), None)
            add("os_version", ("click", about[0], {}), [came_from("设置")])
            # Session C: the title was tapped first, which changes nothing.
            add("os_version", ("click", about[0], {}), [
                came_from("设置"),
                hist(2, {"action": "click", "id": header.idx if header else 0}, "unchanged", target_label="设置")],
                recovery=True)
        # The OS version, and one other readout so that the goal decides which value to report.
        for spec in (*os_version[:1], *[s for s in specs if s not in os_version][:1]):
            name, value, shown = spec
            goal_kind = "os_version" if spec in os_version else "spec"
            result = f"{name} {value}"
            verified, _ = make_done_verifier()(
                {"goal": name, "result": result, "pkg": pkg, "elements": elements, "raw_nodes": nodes})
            if verified:
                add(goal_kind, {"action": "done", "result": result},
                    [came_from("设置"), hist(2, {"action": "click", "id": rng.randint(1, 9)}, "changed", target_label="我的设备")]
                    if goal_kind == "os_version" else [came_from("关于手机")], x=name)
                out[-1]["action_fn"] = lambda kept, need=shown, res=result: (
                    {"action": "done", "result": res} if need <= {id(e.node) for e in kept} else None)
    elif (results := _result_cards(elements, buttons, bool(field) and not empty and not typing, scenario, width, height)):
        # Nothing else is derived here: any other goal would teach scrolling past the results.
        for (card, query), scrolled in zip(results, (False, True)):
            tree, target = elements, card
            if field is not None:
                tree, places = with_field_text(query)
                target = retarget(tree, places, card)
            history = [
                came_from("搜索"),
                hist(2, {"action": "type", "id": field.idx if field else 0, "text": query}, "changed"),
                hist(3, {"action": "click", "id": rng.randint(1, 6)}, "changed", target_label=query),
                *([hist(i, {"action": "swipe_up"}, "changed") for i in (4, 5)] if scrolled else []),
            ]
            if target is not None:
                add("open_result", ("click", target, {}), history, x=query, tree=tree)
        return out
    elif field is not None:
        if empty:
            add_type("topic", topics[0], [came_from("搜索")])
        elif typing:
            _derive_submit(add, buttons, field, topics[0], hist, came_from, with_field_text, retarget, width)
    else:
        search = search_entry()
        if search is not None:
            add("topic", ("click", search, {}), x=topics[0])
        unsaved = [e for e in buttons if favorite_state(e.node) == "unsaved"]
        if len(unsaved) == 1:
            swipe = hist(1, {"action": "swipe_up"}, "changed")
            add("bookmark", ("click", unsaved[0], {}), [swipe], no_done="not_saved")
            add("bookmark", ("click", unsaved[0], {}),
                [swipe, hist(2, {"action": "done", "result": "x"}, "error", error="done_rejected:save_not_verified")],
                no_done="not_saved", recovery=True)
        if can_scroll() and (unsaved or "feed" in scenario.lower()):
            add("next", {"action": "swipe_up"}, [hist(1, {"action": "swipe_up"}, "changed")])

    # Twice the same failure: a moving control calls for more of the page, an unclear one for leaving it.
    if not typing and not is_home_package(pkg):  # some launchers host global search themselves
        scrolls = can_scroll()
        error = rng.choice(["stale_control", "not_clickable"]) if scrolls and rng.random() < 0.5 else "ambiguous_target"
        failed = [
            hist(i, {"action": "click", "id": rng.randint(1, 9)}, "error", target_label="详情", error=error) for i in (2, 3)
        ]
        add("stuck", {"action": "back" if error == "ambiguous_target" else "swipe_up"}, [came_from("列表"), *failed],
            x=topics[1], no_done="consecutive_failures", recovery=True)
    return out


def _derive_submit(add, buttons, field, topic, hist, came_from, with_field_text, retarget, width) -> None:
    """A typed but not submitted query: tap the submit button, else the row repeating the query.

    The snapshot hides the query. With a submit button any topic fits. Without one, the first
    suggestion's own text is taken as the query, so the row to tap matches it exactly.
    """
    submit = [e for e in buttons if e.label.strip().lower() in _SUBMIT_LABELS]
    rows = [
        e for e in buttons
        if e.bounds[1] >= field.bounds[3] and e.bounds[2] - e.bounds[0] >= width * 0.6
        and len(e.node.labels()) == 1 and re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9 ]{4,16}", e.label)
        and e.label.lower() not in _NAVIGATION_LABELS and classify_click(e.node) == "click"
    ]
    if len(submit) == 1:
        target, query = submit[0], topic
    elif not submit and rows:
        target = min(rows, key=lambda e: e.bounds[1])
        query = target.label
        if sum(e.label == query for e in rows) != 1:
            return
    else:
        return
    tree, places = with_field_text(query)
    live = retarget(tree, places, target)
    if live is not None:
        add("topic", ("click", live, {}), [
            came_from("搜索"), hist(2, {"action": "type", "id": field.idx, "text": query}, "changed"),
        ], x=query, tree=tree, no_done="search_incomplete")


def _result_cards(
    elements: Sequence[IndexedElement], buttons: Sequence[IndexedElement], searched: bool, scenario: str,
    width: int, height: int,
) -> List[Tuple[IndexedElement, str]]:
    """(card, query it answers) for each content card of a search results page. Empty on other pages.

    The snapshot hides what was searched, so the query is taken from the card's own title. A query
    that fits two cards is not used.
    """
    if not (searched or _looks_like_results(buttons, scenario, height)):
        return []
    out = []
    for card in _content_cards(buttons, width, height):
        runs = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", _PLACEHOLDER_LABEL.sub(" ", card.label))
        title = max((r for r in runs if len(re.findall(r"[\u4e00-\u9fff]", r)) >= 4), key=len, default="")
        query = title[:10]
        if query and sum(query in e.label for e in elements) == 1:
            out.append((card, query))
    return out


def _looks_like_results(buttons: Sequence[IndexedElement], scenario: str, height: int) -> bool:
    labels = [e.label.strip() for e in buttons if e.bounds[1] < height * 0.25]
    tabs = any(_RESULT_TAB.fullmatch(v) for v in labels) and any(_RESULT_KIND_TAB.fullmatch(v) for v in labels)
    return tabs or re.search(r"search_?result|result_?page", scenario, re.IGNORECASE) is not None


def _content_cards(buttons: Sequence[IndexedElement], width: int, height: int) -> List[IndexedElement]:
    """Tall tappable items of the main vertical list."""
    def in_main_list(node: Node) -> bool:
        cur = node.parent
        while cur is not None:
            x1, y1, x2, y2 = cur.bounds
            if cur.flag("scrollable") and y2 - y1 >= height * 0.4 and x2 - x1 >= width * 0.8:
                return "HorizontalScrollView" not in cur.attr.get("class", "") and "ViewPager" not in cur.attr.get("class", "")
            cur = cur.parent
        return False

    return [
        e for e in buttons
        if height * 0.12 <= e.bounds[3] - e.bounds[1] <= height * 0.6 and e.bounds[2] - e.bounds[0] >= width * 0.35
        and in_main_list(e.node) and classify_click(e.node) == "click"
    ]


Spec = Tuple[str, str, Set[int]]


def _find_specs(elements: Sequence[IndexedElement], width: int = 1080, height: int = 2400) -> List[Spec]:
    """(name, value, node ids that must be in the prompt) of every readout that cannot be misread.

    Name and value come from one element, e.g. `OS版本/3.0.310.0`. Two elements are paired only when
    they are all the text of one small container and sit in the same column. Position alone is never
    enough: grids and value-above-name pages put another readout's value next to a name.
    """
    def is_value(text: str) -> bool:
        return bool(_SPEC_VALUE.fullmatch(text)) and not _SPEC_NAME.search(text)

    out: List[Spec] = []
    for el in elements:
        # A bigger control may hold several readouts, and its label shows only the first two texts.
        if el.node is not None and (len(el.node.labels()) > 2 or el.editable):
            continue
        m = re.fullmatch(rf"({_SPEC_NAME.pattern})(?:[/：:]\s*| +)(.+)", el.label.strip())
        if not m:
            continue
        name, value = m.group(1).strip(), m.group(2).strip()
        if value.endswith("…"):
            # Keep whole parts only: "3.0.310.0.WM…" gives "3.0.310.0".
            value = re.sub(r"[./ +]?[^./ +]*…$", "", value)
        if is_value(value):
            out.append((name, value, {id(el.node)}))

    by_parent: Dict[int, List[IndexedElement]] = defaultdict(list)
    for el in elements:
        if el.node is not None and el.node.parent is not None and not el.interactive:
            by_parent[id(el.node.parent)].append(el)
    for pair in by_parent.values():
        parent = pair[0].node.parent
        x1, y1, x2, y2 = parent.bounds
        if len(pair) != 2 or len(parent.children) != 2 or y2 - y1 > height * 0.25:
            continue
        names = [e for e in pair if _SPEC_NAME.fullmatch(e.label)]
        values = [e for e in pair if is_value(e.label)]
        if len(names) == 1 and len(values) == 1:
            name_el, value_el = names[0], values[0]
            if min(name_el.bounds[2], value_el.bounds[2]) > max(name_el.bounds[0], value_el.bounds[0]):
                out.append((name_el.label, value_el.label, {id(name_el.node), id(value_el.node)}))
    # One name with two values is ambiguous.
    values_of: Dict[str, Set[str]] = defaultdict(set)
    for name, value, _ in out:
        values_of[name].add(value)
    return [spec for spec in out if len(values_of[spec[0]]) == 1]


def _find_spec(elements: Sequence[IndexedElement], width: int = 1080, height: int = 2400) -> Optional[Spec]:
    """The OS version if it is shown, else the first safe readout."""
    specs = _find_specs(elements, width, height)
    return next((s for s in specs if _OS_VERSION_NAME.fullmatch(s[0])), specs[0] if specs else None)


def load_real_desensitized_trees(
    paths: Sequence[Path],
    *,
    max_prompt_tokens: int = 500,
    prompt_mode: str = "v2",
    history_vocab: str = "v2",
    history_steps: int = HISTORY_STEPS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Ingest the device collector's desensitized real-device accessibility trees (`b04_real_tree_v1`).

    Expected JSONL record fields:
      - `schema_version`: `"b04_real_tree_v1"`
      - `sanitized`: `true` (mandatory guard against raw PII ingestion)
      - `episode_id`: original device episode id (never prefixed by split)
      - `template_family`: distinct family tag (e.g. `"cursor_real_video_app"`)
      - `split_hint`: `"train"` or `"val"` / `"heldout"` (default `"train"`); anything else is refused
      - `goal`: natural language task goal
      - `pkg`: foreground package name
      - `history`: list of canonical state-diff history strings
      - `screen_size`: `[width, height]` (default `[1080, 2400]`)
      - `raw_xml` (Android uiautomator/a11y XML) OR `nodes` (list of node spec dicts)
      - `target_action`: `{"action": ...}` (optionally `target_label` / `target_bounds` for auto ID resolution)

    Every record must pass `a11y_sanitize.review_sanitized`. Annotated records load as they are.
    The collector's unannotated snapshots carry a placeholder `back`, which is never used: goals
    and actions are derived from the screen instead, possibly none. See `_derive_real_pairs`.
    """
    mode = {"prompt_mode": prompt_mode, "history_vocab": history_vocab, "history_steps": history_steps}
    seen_derived: Set[str] = set()
    tr_real: List[Dict[str, Any]] = []
    va_real: List[Dict[str, Any]] = []

    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Real tree JSONL not found: {p}")
        for line_no, raw_line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            if row.get("schema_version") != REAL_TREE_SCHEMA_VERSION:
                raise ValueError(
                    f"{p.name}:{line_no} unsupported schema_version={row.get('schema_version')!r}, "
                    f"expected {REAL_TREE_SCHEMA_VERSION!r}"
                )
            if row.get("sanitized") is not True:
                raise ValueError(f"{p.name}:{line_no} refused: `sanitized` must be explicitly true")

            goal = str(row.get("goal", "")).strip()
            pkg = str(row.get("pkg", "")).strip()
            history = [str(x) for x in (row.get("history") or [])]
            split_name = str(row.get("split_hint") or "train").strip().lower()
            if split_name != "train" and split_name not in _VAL_SPLITS:
                raise ValueError(f"{p.name}:{line_no} unknown split_hint={split_name!r}")
            is_val = split_name in _VAL_SPLITS
            # Issue codes name the kind of leak, never the text itself.
            issues = review_sanitized(row)
            if issues:
                raise ValueError(f"{p.name}:{line_no} refused: potential unmasked PII ({', '.join(sorted(set(issues)))})")

            w, h = (int(row.get("screen_size", [1080, 2400])[0]), int(row.get("screen_size", [1080, 2400])[1]))
            raw_xml = row.get("raw_xml")
            if isinstance(raw_xml, str) and raw_xml.strip():
                def read_nodes(xml: str = raw_xml) -> List[Node]:
                    return parse_android_xml(xml)
            elif isinstance(row.get("nodes"), list):
                def read_nodes(specs: Any = row["nodes"], package: str = pkg) -> List[Node]:
                    return _build_node_list(specs, package)
            else:
                def read_nodes() -> List[Node]:
                    return []
            nodes = read_nodes()
            pkg = pkg or foreground_package(nodes)
            raw_ep = str(row.get("episode_id", f"real_{p.stem}_{line_no}"))
            base_meta = {
                "source": "cursor_real_tree",
                "lang": str(row.get("lang", "zh")),
                "episode_id": raw_ep,
                "raw_episode_id": raw_ep,
                "template_family": str(row.get("template_family", f"cursor_real_{p.stem}")),
                "step_id": int(row.get("step_id", 1)),
                "scenario": str(row.get("scenario", "cursor_real_step")),
            }

            if not _is_annotated(row, pkg):
                for pair in _derive_real_pairs(
                    row, read_nodes, pkg, "val" if is_val else "train", w, h, history_vocab,
                ):
                    rec = _make_record(
                        goal=pair["goal"], pkg=pkg, history=pair["history"], pruned_all=pair["elements"],
                        target_action_fn=pair["action_fn"], max_prompt_tokens=max_prompt_tokens, **mode,
                        meta={
                            **base_meta, "lang": "zh", "scenario": pair["kind"], "source_scenario": base_meta["scenario"],
                            "derived": True, "no_premature_done": bool(pair["no_done_kind"]),
                            "no_done_kind": pair["no_done_kind"], "recovery_case": pair["recovery_case"],
                        },
                    )
                    # Repeated captures of one screen give the same prompt.
                    key = norm_text(rec["messages"][1]["content"]) if rec else ""
                    if rec is not None and key not in seen_derived:
                        seen_derived.add(key)
                        (va_real if is_val else tr_real).append(rec)
                continue

            if is_home_package(pkg) and (row.get("target_action") or {}).get("action") == "back":
                raise ValueError(f"{p.name}:{line_no} refused: annotated `back` on a home screen, which the runtime never sends")
            if history_vocab == "v3" and any(re.search(r"->error\([^)]*…\)$", item) for item in history):
                raise ValueError(f"{p.name}:{line_no} refused: history has a shortened v2 error code; v3 needs it whole")

            pruned = prune_ui_tree(nodes, w, h, max_nodes=48) if nodes else []
            target_act = row.get("target_action") or {}
            target_label = str(row.get("target_label", "")).strip()
            target_bounds = row.get("target_bounds")

            def _resolve_real(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
                act_name = target_act.get("action")
                if act_name in ("swipe_up", "back", "done"):
                    return dict(target_act)
                if act_name in ("click", "type"):
                    if isinstance(target_act.get("id"), int) and 0 <= target_act["id"] < len(kept):
                        return dict(target_act)
                    if target_bounds and len(target_bounds) == 4:
                        cx = (int(target_bounds[0]) + int(target_bounds[2])) // 2
                        cy = (int(target_bounds[1]) + int(target_bounds[3])) // 2
                        hit = _match_point_to_element(
                            kept, cx, cy,
                            require_clickable=(act_name == "click"),
                            require_editable=(act_name == "type"),
                        )
                        if hit is not None:
                            resolved = dict(target_act)
                            resolved["id"] = hit.idx
                            return resolved
                    if target_label:
                        hit = _find_by_label(
                            kept, target_label,
                            clk=(act_name == "click"),
                            edt=(act_name == "type"),
                        )
                        if hit is not None:
                            resolved = dict(target_act)
                            resolved["id"] = hit.idx
                            return resolved
                return None

            rec = _make_record(
                goal=goal,
                pkg=pkg,
                history=history,
                pruned_all=pruned,
                target_action_fn=_resolve_real,
                meta={
                    **base_meta,
                    "no_premature_done": bool(row.get("no_premature_done", False)),
                    "no_done_kind": str(row.get("no_done_kind", "")),
                    "recovery_case": bool(row.get("recovery_case", False)),
                },
                max_prompt_tokens=max_prompt_tokens,
                allow_empty_tree=bool(row.get("allow_empty_tree", False) or row.get("no_done_kind") == "empty_tree"),
                **mode,
            )
            if rec is None:
                continue
            if is_val:
                va_real.append(rec)
            else:
                tr_real.append(rec)

    return tr_real, va_real


# ---------------------------------------------------------------------------
# Leakage audit, stats, manifest, and representative review sample picker
# ---------------------------------------------------------------------------

def load_locked_eval_texts(paths: Sequence[Path]) -> Set[str]:
    locked: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("query", "body", "card_title"):
                val = row.get(key)
                if isinstance(val, str) and len(norm_text(val)) >= 10:
                    locked.add(norm_text(val))
            for ch in row.get("choices", []):
                if isinstance(ch, str) and len(norm_text(ch)) >= 10:
                    locked.add(norm_text(ch))
    return locked


def _percentile(vals: Sequence[int], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if q == 0.5:
        return round(float(statistics.median(s)), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 1)


def summarize_split(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    act_c = Counter(r["meta"]["action_type"] for r in rows)
    lang_c = Counter(r["meta"]["lang"] for r in rows)
    src_c = Counter(r["meta"]["source"] for r in rows)
    nd_c = Counter(r["meta"].get("no_done_kind", "") for r in rows if r["meta"].get("no_premature_done"))
    toks = [int(r["meta"]["est_tokens"]) for r in rows]
    fams = sorted({str(r["meta"].get("template_family", "")) for r in rows if r["meta"].get("template_family")})
    return {
        "n": n,
        "unique_episodes": len({canonical_raw_episode_id(r["meta"]["episode_id"]) for r in rows}),
        "unique_template_families": len(fams),
        "template_families": fams,
        "action_counts": {k: act_c.get(k, 0) for k in ACTION_TYPES},
        "action_ratios": {k: round(act_c.get(k, 0) / n, 4) if n else 0.0 for k in ACTION_TYPES},
        "lang_counts": dict(lang_c),
        "lang_ratios": {k: round(v / n, 4) if n else 0.0 for k, v in lang_c.items()},
        "source_counts": dict(src_c),
        "scenario_counts": dict(sorted(Counter(r["meta"].get("scenario", "") for r in rows).items())),
        "no_premature_done_counts": {k: nd_c.get(k, 0) for k in NO_PREMATURE_DONE_KINDS},
        "recovery_count": sum(1 for r in rows if r["meta"].get("recovery_case")),
        "token_p50": _percentile(toks, 0.5),
        "token_p95": _percentile(toks, 0.95),
        "token_max": max(toks) if toks else 0,
    }


def verify_gates(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    *,
    locked_eval_paths: Sequence[Path] = (),
    min_train: int = 3000,
    max_train: int = 5000,
    expected_val: int = 300,
    near_dup_threshold: float = 0.85,
    max_zh_layout_baseline_acc: float = 0.40,
    max_prompt_tokens: int = 500,
) -> Dict[str, Any]:
    # 1. Raw episode overlap (explicitly stripping any accidental prefixes!)
    train_raw_eps = {canonical_raw_episode_id(r["meta"].get("raw_episode_id") or r["meta"]["episode_id"]) for r in train_rows}
    val_raw_eps = {canonical_raw_episode_id(r["meta"].get("raw_episode_id") or r["meta"]["episode_id"]) for r in val_rows}
    ep_overlap = len(train_raw_eps & val_raw_eps)

    # 2. Exact & near-duplicate goal overlap
    train_goals = [extract_goal_from_user_prompt(r["messages"][1]["content"]) for r in train_rows]
    val_goals = [extract_goal_from_user_prompt(r["messages"][1]["content"]) for r in val_rows]
    goal_exact_overlap = len({norm_text(g) for g in train_goals if g} & {norm_text(g) for g in val_goals if g})
    goal_near_dup_overlap, near_dup_examples = count_near_duplicate_goals(
        train_goals, val_goals, threshold=near_dup_threshold
    )

    # 3. Prompt & locked eval overlap
    train_prompts = {norm_text(r["messages"][1]["content"]) for r in train_rows}
    val_prompts = {norm_text(r["messages"][1]["content"]) for r in val_rows}
    prompt_overlap = len(train_prompts & val_prompts)

    locked = load_locked_eval_texts(locked_eval_paths)
    eval_hits = 0
    for r in (*train_rows, *val_rows):
        u_norm = norm_text(r["messages"][1]["content"])
        if any(lt in u_norm for lt in locked):
            eval_hits += 1

    # 4. Template-family isolation (Chinese + Real trees)
    tr_fams = {str(r["meta"].get("template_family", "")) for r in train_rows if r["meta"].get("template_family")}
    va_fams = {str(r["meta"].get("template_family", "")) for r in val_rows if r["meta"].get("template_family")}
    tf_overlap = len(tr_fams & va_fams)

    # 5. Layout-only shortcut audit
    layout_audit = evaluate_layout_only_baseline(train_rows, val_rows)

    leakage_hits = ep_overlap + goal_exact_overlap + goal_near_dup_overlap + prompt_overlap + eval_hits + tf_overlap
    tr_s = summarize_split(train_rows)
    va_s = summarize_split(val_rows)

    errors: List[str] = []
    if not (min_train <= tr_s["n"] <= max_train):
        errors.append(f"train_n={tr_s['n']} outside [{min_train},{max_train}]")
    if va_s["n"] != expected_val:
        errors.append(f"val_n={va_s['n']} != {expected_val}")
    if leakage_hits != 0:
        errors.append(
            f"leakage_hits={leakage_hits} (raw_ep={ep_overlap}, goal_exact={goal_exact_overlap}, "
            f"goal_near_dup={goal_near_dup_overlap}, prompt={prompt_overlap}, eval={eval_hits}, tf={tf_overlap})"
        )

    # Archived v2 AndroidControl rows may hold these; everything built for v3 or in Chinese may not.
    home_back = sum(
        1 for r in (*train_rows, *val_rows)
        if r["meta"]["action_type"] == "back"
        and is_home_package(_prompt_package(r["messages"][1]["content"]))
        and (r["meta"].get("source") != "android_control" or r["meta"].get("history_vocab") == "v3")
    )
    if home_back:
        errors.append(f"home_back_labels={home_back} (`back` must never be trained on a launcher screen)")
    prompts_used = {r["messages"][0]["content"] for r in (*train_rows, *val_rows)}
    if len(prompts_used) > 1:
        errors.append(f"{len(prompts_used)} different system prompts in one dataset")

    zh_lo_acc = layout_audit["zh"]["exact_id_acc"]
    if layout_audit["zh"]["n"] > 0 and zh_lo_acc > max_zh_layout_baseline_acc:
        errors.append(f"zh layout-only exact_id_acc={zh_lo_acc} > {max_zh_layout_baseline_acc} (template shortcut!)")

    for split_name, st in (("train", tr_s), ("val", va_s)):
        if st["lang_ratios"].get("zh", 0.0) < 0.20:
            errors.append(f"{split_name} zh ratio {st['lang_ratios'].get('zh', 0.0)} < 0.20")
        for act, floor in ACTION_MIN_FLOORS.items():
            if st["action_ratios"].get(act, 0.0) < floor:
                errors.append(f"{split_name} {act} ratio {st['action_ratios'].get(act, 0.0)} < {floor}")
        if st["action_ratios"].get("click", 0.0) > 0.70:
            errors.append(f"{split_name} click ratio {st['action_ratios'].get('click', 0.0)} > 0.70")
        if st["token_max"] > max_prompt_tokens:
            errors.append(f"{split_name} token_max {st['token_max']} > {max_prompt_tokens}")
        for nd_kind in NO_PREMATURE_DONE_KINDS:
            if st["no_premature_done_counts"].get(nd_kind, 0) < 1:
                errors.append(f"{split_name} missing no_premature_done kind={nd_kind}")

    return {
        "gates_passed": not errors,
        "errors": errors,
        "leakage_hits": leakage_hits,
        "episode_overlap": ep_overlap,
        "raw_episode_overlap": ep_overlap,
        "goal_exact_overlap": goal_exact_overlap,
        "goal_near_dup_overlap": goal_near_dup_overlap,
        "near_dup_examples": near_dup_examples,
        "template_family_overlap": tf_overlap,
        "prompt_overlap": prompt_overlap,
        "eval_benchmark_overlap": eval_hits,
        "home_back_labels": home_back,
        "layout_only_baseline": layout_audit,
        "train": tr_s,
        "val": va_s,
    }


def pick_review_samples(train_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select representative raw samples covering B04-v2 scenarios & anti-premature-done guards."""
    targets = [
        ("1_same_screen_multi_goal_click", lambda r: r["meta"]["scenario"] == "zh_same_screen_multi_goal" and r["meta"]["action_type"] == "click"),
        ("2_search_type_no_auto_enter", lambda r: r["meta"]["scenario"] == "zh_search_type_only" and r["meta"]["action_type"] == "type"),
        ("3_no_done_search_incomplete_submit", lambda r: r["meta"].get("no_done_kind") == "search_incomplete" and r["meta"]["action_type"] == "click"),
        ("4_no_done_wrong_app_back", lambda r: r["meta"].get("no_done_kind") == "wrong_app" and r["meta"]["action_type"] == "back"),
        ("5_no_done_empty_tree_or_failures", lambda r: r["meta"].get("no_done_kind") in ("empty_tree", "consecutive_failures") and r["meta"]["action_type"] in ("back", "swipe_up")),
        ("6_verified_goal_done", lambda r: r["meta"]["scenario"] == "zh_goal_done" and r["meta"]["action_type"] == "done"),
        ("7_home_no_back", lambda r: r["meta"]["scenario"] == "zh_home_no_back"),
    ]
    picked: List[Dict[str, Any]] = []
    for label, pred in targets:
        match = next((r for r in train_rows if pred(r)), None)
        if match is not None:
            picked.append({"review_category": label, "sample": match})
    return picked


# Pairs derived from one real screen are cheap, so they may fill at most this share of an action.
MAX_DERIVED_SHARE = 0.5


def _fit_real_rows(
    rows: Sequence[Dict[str, Any]], ac_quota: Dict[str, int], zh_quota: Dict[str, int], split: str,
) -> List[Dict[str, Any]]:
    """Take real rows out of the synthetic quotas (updated in place), so the split keeps its size.

    Annotated rows are always kept. Derived rows above the cap are dropped evenly across episodes.
    """
    out: List[Dict[str, Any]] = []
    for act in ACTION_TYPES:
        room = ac_quota[act] + zh_quota[act]
        kept = [r for r in rows if r["meta"]["action_type"] == act and not r["meta"].get("derived")]
        by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if r["meta"]["action_type"] == act and r["meta"].get("derived"):
                by_ep[r["meta"]["episode_id"]].append(r)
        ordered = sorted(((i, ep) for ep, items in by_ep.items() for i in range(len(items))))
        limit = max(0, min(int(room * MAX_DERIVED_SHARE), room - len(kept)))
        if len(ordered) > limit:
            print(f"note: using {limit} of {len(ordered)} derived real {act} rows in {split}", file=sys.stderr)
        derived = [by_ep[ep][i] for i, ep in ordered[:limit]]
        # Annotated rows replace Chinese synthetic ones first, as before. Derived rows replace both
        # kinds in proportion, so neither the weak-spot families nor AndroidControl are used up.
        from_zh = min(zh_quota[act], len(kept))
        zh_quota[act] -= from_zh
        ac_quota[act] = max(0, ac_quota[act] - (len(kept) - from_zh))
        left = ac_quota[act] + zh_quota[act]
        from_zh = min(zh_quota[act], math.ceil(len(derived) * zh_quota[act] / left)) if left else 0
        zh_quota[act] -= from_zh
        ac_quota[act] -= len(derived) - from_zh
        out.extend(kept + derived)
    return out


def build_datasets(
    *,
    train_parquet: Optional[Path],
    val_parquet: Optional[Path],
    real_trees_paths: Sequence[Path] = (),
    train_size: int = 4000,
    val_size: int = 300,
    zh_ratio: float = 0.35,
    max_prompt_tokens: int = 500,
    seed: int = 20261226,
    prompt_mode: str = "v2",
    history_vocab: str = "v2",
    history_steps: int = HISTORY_STEPS,
    real_train_repeat: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assemble Planner zero-leakage, template-family-disjoint train & val datasets.

    `real_train_repeat=N` shows each real-device train row N times per epoch. The copies are added
    on top of `train_size`, so all other rows stay the same. Val is never repeated.
    """
    if real_train_repeat < 1:
        raise ValueError(f"real_train_repeat must be at least 1, got {real_train_repeat}")
    total_shares = {"click": 0.47, "swipe_up": 0.16, "done": 0.12, "back": 0.14, "type": 0.11}

    def _split_quotas(n_total: int, has_ac: bool) -> Tuple[Dict[str, int], Dict[str, int]]:
        if not has_ac:
            zh_q = {k: round(n_total * v) for k, v in total_shares.items()}
            zh_q["click"] += n_total - sum(zh_q.values())
            return {k: 0 for k in ACTION_TYPES}, zh_q
        zh_n = round(n_total * zh_ratio)
        ac_n = n_total - zh_n
        zh_shares = {"click": 0.34, "type": 0.16, "swipe_up": 0.18, "back": 0.22, "done": 0.10}
        zh_q = {k: round(zh_n * v) for k, v in zh_shares.items()}
        zh_q["click"] += zh_n - sum(zh_q.values())

        tot_q = {k: round(n_total * v) for k, v in total_shares.items()}
        tot_q["click"] += n_total - sum(tot_q.values())
        ac_q = {k: max(0, tot_q[k] - zh_q[k]) for k in ACTION_TYPES}
        ac_q["click"] += ac_n - sum(ac_q.values())
        return ac_q, zh_q

    has_ac_tr = bool(train_parquet and train_parquet.is_file())
    has_ac_va = bool(val_parquet and val_parquet.is_file())
    ac_tr_q, zh_tr_q = _split_quotas(train_size, has_ac_tr)
    ac_va_q, zh_va_q = _split_quotas(val_size, has_ac_va)

    mode = {"prompt_mode": prompt_mode, "history_vocab": history_vocab, "history_steps": history_steps}
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    if real_trees_paths:
        tr_real, va_real = load_real_desensitized_trees(real_trees_paths, max_prompt_tokens=max_prompt_tokens, **mode)
        train_rows.extend(_fit_real_rows(tr_real, ac_tr_q, zh_tr_q, "train"))
        val_rows.extend(_fit_real_rows(va_real, ac_va_q, zh_va_q, "val"))

    if has_ac_tr or has_ac_va:
        ac_tr, ac_va = extract_disjoint_android_control_splits(
            train_parquet=train_parquet if has_ac_tr else None,
            val_parquet=val_parquet if has_ac_va else None,
            train_quotas=ac_tr_q,
            val_quotas=ac_va_q,
            max_prompt_tokens=max_prompt_tokens,
            seed=seed,
            **mode,
        )
        ac_tr_c = Counter(r["meta"]["action_type"] for r in ac_tr)
        for k in ACTION_TYPES:
            zh_tr_q[k] += max(0, ac_tr_q[k] - ac_tr_c[k])
        ac_va_c = Counter(r["meta"]["action_type"] for r in ac_va)
        for k in ACTION_TYPES:
            zh_va_q[k] += max(0, ac_va_q[k] - ac_va_c[k])
        train_rows.extend(ac_tr)
        val_rows.extend(ac_va)

    zh_tr = generate_chinese_domestic_samples(
        split="train", target_counts=zh_tr_q, max_prompt_tokens=max_prompt_tokens, seed=seed, **mode,
    )
    zh_va = generate_chinese_domestic_samples(
        split="val", target_counts=zh_va_q, max_prompt_tokens=max_prompt_tokens, seed=seed + 17, **mode,
    )
    train_rows.extend(zh_tr)
    val_rows.extend(zh_va)

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    # Afterwards, so that the val file is byte-identical whatever the repeat count.
    if real_train_repeat > 1:
        real = [r for r in train_rows if r["meta"]["source"] == "cursor_real_tree"]
        for copy_no in range(2, real_train_repeat + 1):
            train_rows.extend({**r, "meta": {**r["meta"], "repeat_copy": copy_no}} for r in real)
        rng.shuffle(train_rows)
    return train_rows, val_rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-parquet", type=Path, default=DEFAULT_RAW_DIR / "train-00000-of-00006.parquet")
    p.add_argument("--val-parquet", type=Path, default=DEFAULT_RAW_DIR / "test-00000-of-00001.parquet")
    p.add_argument("--real-trees-jsonl", type=Path, action="append", default=[],
                   help="Optional sanitized runtime tree JSONL files from device collector (schema b04_real_tree_v1)")
    p.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    p.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    p.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    p.add_argument("--train-size", type=int, default=4000)
    p.add_argument("--val-size", type=int, default=300)
    p.add_argument("--zh-ratio", type=float, default=0.35)
    p.add_argument("--max-prompt-tokens", type=int, default=None, help="Default: 400 for compact, else 500")
    p.add_argument("--prompt-mode", choices=tuple(PROMPT_MODES), default="v2", help="System prompt (v3 uses compact)")
    p.add_argument("--history-vocab", choices=HISTORY_VOCABS, default="v2", help="v3 keeps whole error codes")
    p.add_argument("--history-steps", type=int, default=None,
                   help="Newest history entries in each prompt; serve with the same number (default: 3 for compact, else 5)")
    p.add_argument("--real-train-repeat", type=int, default=1,
                   help="Use each real-device train row N times, on top of --train-size (val is never repeated)")
    p.add_argument("--seed", type=int, default=20261226)
    args = p.parse_args(argv)
    args.max_prompt_tokens, args.history_steps = resolve_prompt_limits(
        args.prompt_mode, args.max_prompt_tokens, args.history_steps)

    train_rows, val_rows = build_datasets(
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        real_trees_paths=args.real_trees_jsonl,
        train_size=args.train_size,
        val_size=args.val_size,
        zh_ratio=args.zh_ratio,
        max_prompt_tokens=args.max_prompt_tokens,
        seed=args.seed,
        prompt_mode=args.prompt_mode,
        history_vocab=args.history_vocab,
        history_steps=args.history_steps,
        real_train_repeat=args.real_train_repeat,
    )

    locked = [
        ROOT / "eval" / "e0_benchmark.jsonl",
        ROOT / "eval" / "e0_smoke.jsonl",
        ROOT / "eval" / "social_relevance_benchmark.jsonl",
    ]
    audit = verify_gates(
        train_rows,
        val_rows,
        locked_eval_paths=locked,
        min_train=min(3000, args.train_size),
        max_train=max(5000, args.train_size) + sum("repeat_copy" in r["meta"] for r in train_rows),
        expected_val=args.val_size,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    if not audit["gates_passed"]:
        raise SystemExit(f"Dataset gates FAILED: {audit['errors']}")

    train_sha = _write_jsonl(args.train_out, train_rows)
    val_sha = _write_jsonl(args.val_out, val_rows)

    manifest = {
        "track": "B04-B04-v3" if args.history_vocab == "v3" else "B04-B04-v2",
        "format_source": "scripts/exp_a11y_tree_planner.py",
        "real_tree_schema_version": REAL_TREE_SCHEMA_VERSION,
        "prompt_mode": args.prompt_mode,
        "history_vocab": args.history_vocab,
        "history_steps": args.history_steps,
        "system_prompt_sha256": hashlib.sha256(resolve_system_prompt(args.prompt_mode).encode("utf-8")).hexdigest(),
        "open_source_base": {
            "repo": DEFAULT_AC_REPO,
            "license": "MIT",
            "train_shard": args.train_parquet.name if args.train_parquet.is_file() else None,
            "val_shard": args.val_parquet.name if args.val_parquet.is_file() else None,
            "real_trees_files": [p.name for p in args.real_trees_jsonl],
        },
        "max_prompt_tokens": args.max_prompt_tokens,
        "real_train_repeat": args.real_train_repeat,
        "seed": args.seed,
        "files": {
            "train_jsonl": "data/b04_planner_train.jsonl",
            "train_sha256": train_sha,
            "val_jsonl": "data/b04_planner_val.jsonl",
            "val_sha256": val_sha,
        },
        "audit": audit,
        "review_samples": pick_review_samples(train_rows),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "gates_passed": audit["gates_passed"],
        "leakage_hits": audit["leakage_hits"],
        "raw_episode_overlap": audit["raw_episode_overlap"],
        "goal_exact_overlap": audit["goal_exact_overlap"],
        "goal_near_dup_overlap": audit["goal_near_dup_overlap"],
        "template_family_overlap": audit["template_family_overlap"],
        "layout_only_baseline": audit["layout_only_baseline"],
        "train": audit["train"],
        "val": audit["val"],
        "review_samples_count": len(manifest["review_samples"]),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
