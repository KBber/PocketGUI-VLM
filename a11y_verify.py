"""Independent state verification for accessibility actions.

``changed=true`` from the bridge is only an event-seq hint. Task completion is
never decided here; this module only reports evidence for an upper verifier.
"""

import hashlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

from a11y_executor import favorite_state
from ui_tree import Node, foreground_package, parse

_NOISE_TEXT = re.compile(
    r"(点赞|喜欢|评论|弹幕|播放|进度|倒计时|福袋|\d{1,2}:\d{2}|^\d+[\d.万亿wWkK+]*$)"
)
_LOADING = ("加载中", "正在加载", "请稍候", "loading")


def _stable_label(node: Node) -> str:
    text = (node.attr.get("text") or "").strip()
    desc = (node.attr.get("content-desc") or "").strip()
    label = text or desc
    if not label or _NOISE_TEXT.search(label):
        return ""
    return label


def page_signature(nodes: Sequence[Node], ignore_pkgs: Tuple[str, ...] = ("com.android.systemui",)) -> str:
    """Stable page signature that ignores counters, playback clocks and danmaku."""
    rows = []
    for node in nodes:
        if node.attr.get("package") in ignore_pkgs or node.area <= 0:
            continue
        rows.append((
            node.attr.get("package", ""),
            node.attr.get("class", ""),
            node.attr.get("resource-id", ""),
            _stable_label(node),
            "1" if node.flag("clickable") else "0",
            "1" if node.flag("scrollable") else "0",
        ))
    digest = hashlib.sha1(repr(rows).encode("utf-8")).hexdigest()
    return digest


def classify_tree(nodes: Sequence[Node], expected_pkg: str = "") -> str:
    if not nodes:
        return "empty_tree"
    texts = " ".join(
        (n.attr.get("text") or "") + " " + (n.attr.get("content-desc") or "")
        for n in nodes
    )
    if any(marker in texts for marker in _LOADING) and len(nodes) < 4:
        return "loading"
    pkg = foreground_package(nodes)
    if expected_pkg and pkg and pkg != expected_pkg:
        return "wrong_app"
    if not pkg:
        return "empty_tree"
    return "ready"


def _edit_text(nodes: Sequence[Node]) -> str:
    focused = [
        n.attr.get("text", "")
        for n in nodes
        if n.flag("focused") and ("EditText" in n.attr.get("class", "") or n.flag("editable"))
    ]
    if focused:
        return focused[0]
    edits = [
        n.attr.get("text", "")
        for n in nodes
        if "EditText" in n.attr.get("class", "") or n.flag("editable")
    ]
    return edits[0] if len(edits) == 1 else ""


def _favorite_snapshot(nodes: Sequence[Node]) -> Dict[str, str]:
    states = {}
    for node in nodes:
        state = favorite_state(node)
        if state != "unknown":
            key = node.attr.get("resource-id") or node.attr.get("content-desc") or node.attr.get("text")
            states[str(key)] = state
    return states


def state_diff(before: Sequence[Node], after: Sequence[Node], expected_pkg: str = "") -> Dict:
    before_kind = classify_tree(before, expected_pkg)
    after_kind = classify_tree(after, expected_pkg)
    before_sig = page_signature(before)
    after_sig = page_signature(after)
    before_pkg = foreground_package(before) if before else ""
    after_pkg = foreground_package(after) if after else ""
    text_before = _edit_text(before)
    text_after = _edit_text(after)
    fav_before = _favorite_snapshot(before)
    fav_after = _favorite_snapshot(after)
    kinds: List[str] = []
    if after_kind in ("empty_tree", "loading", "wrong_app"):
        kinds.append(after_kind)
    if before_pkg and after_pkg and before_pkg != after_pkg:
        kinds.append("page_changed")
    elif before_sig != after_sig and after_kind == "ready":
        kinds.append("page_changed")
    if text_before != text_after:
        kinds.append("text_changed")
    if fav_before != fav_after and fav_after:
        kinds.append("favorite_flipped")
    selected_before = tuple(n.bounds for n in before if n.flag("selected"))
    selected_after = tuple(n.bounds for n in after if n.flag("selected"))
    if selected_before != selected_after:
        kinds.append("selection_flipped")
    if not kinds and before_sig == after_sig:
        kinds.append("noise_only" if before and after else "unknown")
    if not kinds:
        kinds.append("unknown")
    return {
        "kinds": kinds,
        "before_kind": before_kind,
        "after_kind": after_kind,
        "before_signature": before_sig,
        "after_signature": after_sig,
        "package_before": before_pkg,
        "package_after": after_pkg,
        "text_before": text_before,
        "text_after": text_after,
        "favorite_before": fav_before,
        "favorite_after": fav_after,
        "signature_changed": before_sig != after_sig,
    }


def readback_evidence(
    xml_or_nodes,
    expected_pkg: str = "",
    *,
    before_nodes: Optional[Sequence[Node]] = None,
) -> Dict:
    """Generic evidence for Codex task verifiers. Does not decide task success."""
    nodes = parse(xml_or_nodes) if isinstance(xml_or_nodes, str) else list(xml_or_nodes or [])
    kind = classify_tree(nodes, expected_pkg)
    pkg = foreground_package(nodes) if nodes else ""
    candidates = []
    for node in nodes:
        label = _stable_label(node)
        if label and node.flag("clickable"):
            candidates.append({
                "label": label,
                "bounds": list(node.bounds),
                "resource_id": node.attr.get("resource-id", ""),
            })
    evidence = {
        "package": pkg,
        "expected_package": expected_pkg,
        "tree_kind": kind,
        "search_text": _edit_text(nodes),
        "candidates": candidates[:24],
        "content_count": len(candidates),
        "detail_id": next(
            (_stable_label(n) for n in nodes if _stable_label(n) and not n.flag("clickable")),
            "",
        ),
        "favorite": _favorite_snapshot(nodes),
        "signature": page_signature(nodes) if nodes else "",
        "node_count": len(nodes),
        "verified_success": False,
    }
    if before_nodes is not None:
        evidence["state_diff"] = state_diff(before_nodes, nodes, expected_pkg)
        evidence["favorite_before"] = _favorite_snapshot(before_nodes)
        evidence["favorite_after"] = evidence["favorite"]
    if kind != "ready":
        evidence["verified_success"] = False
    return evidence


def action_verified(diff: Dict, *, expect: str) -> bool:
    """Whether the observed diff matches the requested effect. Noise never verifies."""
    if diff.get("after_kind") in ("empty_tree", "loading", "wrong_app"):
        return False
    kinds = set(diff.get("kinds") or [])
    if "noise_only" in kinds or kinds == {"unknown"}:
        return False
    mapping = {
        "page": "page_changed",
        "text": "text_changed",
        "favorite": "favorite_flipped",
        "selection": "selection_flipped",
        "scroll": "page_changed",
    }
    needed = mapping.get(expect)
    return bool(needed and needed in kinds)
