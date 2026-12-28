"""Independent state verification for accessibility actions.

``changed=true`` from the bridge is only an event-seq hint. Task completion is
never decided here; this module only reports evidence for an upper verifier.
"""

import hashlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

from a11y_executor import favorite_state, node_in_tree
from a11y_identity import RelocateError, content_dict, require_same_content, snapshot_content
from ui_tree import Node, foreground_package, parse

_NOISE_TEXT = re.compile(
    r"(点赞|喜欢|评论|弹幕|播放|进度|倒计时|福袋|\d{1,2}:\d{2}|^\d+[\d.万亿wWkK+]*$)"
)
_COUNT_TOKEN = re.compile(r"[\d.]+[万亿wWkK+]?")
_LOADING = ("加载中", "正在加载", "请稍候", "loading")
_CHROME = frozenset({
    "首页", "搜索", "我", "消息", "关注", "朋友", "返回", "关闭", "我知道了",
    "设置", "取消", "确定", "允许", "拒绝",
})
_ACTIONISH = re.compile(r"(收藏|点赞|评论|分享|关注|按钮)")


def _raw_label(node: Node) -> str:
    text = (node.attr.get("text") or "").strip()
    desc = (node.attr.get("content-desc") or "").strip()
    hint = (node.attr.get("hint") or "").strip()
    return text or desc or hint


def _normalize_label(label: str) -> str:
    if not label:
        return ""
    cleaned = _COUNT_TOKEN.sub("", label)
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = cleaned.replace(",,", ",").replace("，，", "，").strip(" ,，")
    return cleaned


def _stable_label(node: Node) -> str:
    label = _raw_label(node)
    if not label or _NOISE_TEXT.search(label):
        return ""
    return _normalize_label(label) or label


def _page_label(node: Node) -> str:
    """Page signature labels exclude favorite/action chrome so a save flip is not a new page."""
    label = _stable_label(node)
    if not label or _ACTIONISH.search(label):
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
            _page_label(node),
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


def _is_editable(node: Node) -> bool:
    return node.flag("editable") or "EditText" in node.attr.get("class", "")


def _edit_fields(nodes: Sequence[Node]) -> List[Node]:
    return [n for n in nodes if _is_editable(n) and n.area > 0]


def _edit_text(nodes: Sequence[Node]) -> str:
    focused = [n.attr.get("text", "") for n in _edit_fields(nodes) if n.flag("focused")]
    if len(focused) == 1:
        return focused[0]
    edits = [n.attr.get("text", "") for n in _edit_fields(nodes)]
    return edits[0] if len(edits) == 1 else ""


def favorite_identity_key(node: Node) -> str:
    rid = node.attr.get("resource-id", "").strip()
    if rid:
        return "rid:" + rid
    # Bounds stay stable across 未收藏/已收藏 flips; labels do not.
    return "bnd:" + ",".join(str(v) for v in node.bounds)


def _favorite_snapshot(nodes: Sequence[Node]) -> Dict[str, str]:
    states = {}
    for node in nodes:
        state = favorite_state(node)
        if state != "unknown":
            states[favorite_identity_key(node)] = state
    return states


def _content_labels(nodes: Sequence[Node]) -> Tuple[str, ...]:
    labels = []
    for node in nodes:
        if not node.flag("clickable") or node.area <= 0:
            continue
        label = _stable_label(node)
        if not label or label in _CHROME or _ACTIONISH.search(label):
            continue
        labels.append(label)
    return tuple(labels)


def _chrome_labels(nodes: Sequence[Node]) -> Tuple[str, ...]:
    """Navigation chrome only. Content titles are not treated as page identity."""
    labels = []
    for node in nodes:
        label = _stable_label(node)
        if label and label in _CHROME:
            labels.append(label)
    return tuple(labels)


def content_count(nodes: Sequence[Node]) -> int:
    return len(_content_labels(nodes))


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
    content_before = _content_labels(before)
    content_after = _content_labels(after)
    chrome_before = _chrome_labels(before)
    chrome_after = _chrome_labels(after)
    ident_before = snapshot_content(before, expected_pkg)
    ident_after = snapshot_content(after, expected_pkg)
    kinds: List[str] = []
    if after_kind in ("empty_tree", "loading", "wrong_app"):
        kinds.append(after_kind)
    selected_before = tuple(n.bounds for n in before if n.flag("selected"))
    selected_after = tuple(n.bounds for n in after if n.flag("selected"))
    selection_flipped = selected_before != selected_after
    text_changed = text_before != text_after
    content_replaced = (
        ident_before.known() and ident_after.known() and not ident_before.same_as(ident_after)
    )
    feed_changed = content_before != content_after and after_kind == "ready"
    same_content = not content_replaced and not feed_changed
    flipped = False
    if same_content:
        for key, state in fav_after.items():
            prev = fav_before.get(key)
            if prev in ("saved", "unsaved") and state in ("saved", "unsaved") and prev != state:
                flipped = True
    has_scrollable = any(n.flag("scrollable") for n in before) or any(
        n.flag("scrollable") for n in after
    )
    nav_changed = bool(before_pkg and after_pkg and before_pkg != after_pkg) or (
        after_kind == "ready" and chrome_before != chrome_after
    )
    if nav_changed:
        kinds.append("page_changed")
    elif (
        before_sig != after_sig
        and after_kind == "ready"
        and not flipped
        and not selection_flipped
        and not text_changed
        and (not has_scrollable or (not feed_changed and not content_replaced))
    ):
        kinds.append("page_changed")
    if (feed_changed or content_replaced) and after_kind == "ready":
        kinds.append("content_changed")
    if (
        has_scrollable
        and feed_changed
        and after_kind == "ready"
        and not nav_changed
        and before_pkg == after_pkg
    ):
        kinds.append("scroll_changed")
    if text_changed:
        kinds.append("text_changed")
    if flipped:
        kinds.append("favorite_flipped")
        kinds.append("control_state_changed")
    if selection_flipped:
        kinds.append("selection_flipped")
        kinds.append("control_state_changed")
    if same_content and fav_before != fav_after and not flipped:
        kinds.append("control_state_changed")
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
        "content_before": list(content_before),
        "content_after": list(content_after),
        "content_count_before": len(content_before),
        "content_count_after": len(content_after),
        "content_identity_before": content_dict(ident_before),
        "content_identity_after": content_dict(ident_after),
        "signature_changed": before_sig != after_sig,
    }


def favorite_transition(
    before: Sequence[Node],
    after: Sequence[Node],
    target: Node,
    *,
    direction: str,
    expected_pkg: str = "",
) -> bool:
    """True only when the same content and favorite control flipped as requested."""
    try:
        require_same_content(before, after, expected_pkg=expected_pkg)
    except RelocateError:
        return False
    if expected_pkg:
        before_pkg = foreground_package(before) if before else ""
        after_pkg = foreground_package(after) if after else ""
        if before_pkg != expected_pkg or after_pkg != expected_pkg:
            return False
    key = favorite_identity_key(target)
    before_state = _favorite_snapshot(before).get(key)
    if before_state is None and node_in_tree(target, before):
        before_state = favorite_state(target)
    after_map = _favorite_snapshot(after)
    after_state = after_map.get(key)
    if after_state is None:
        # Same control may keep identity via relocated node with same rid/label.
        for node in after:
            if favorite_state(node) != "unknown" and favorite_identity_key(node) == key:
                after_state = favorite_state(node)
                break
    if direction == "favorite":
        return before_state == "unsaved" and after_state == "saved"
    if direction == "unfavorite":
        return before_state == "saved" and after_state == "unsaved"
    return False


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
        "content_count": content_count(nodes),
        "detail_id": next(
            (_stable_label(n) for n in nodes if _stable_label(n) and not n.flag("clickable")),
            "",
        ),
        "favorite": _favorite_snapshot(nodes),
        "content_identity": content_dict(snapshot_content(nodes, expected_pkg)),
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
    if expect == "page":
        return "page_changed" in kinds
    if expect == "scroll":
        if "scroll_changed" in kinds or "content_changed" in kinds:
            return True
        return False
    if expect == "text":
        return "text_changed" in kinds
    if expect == "favorite":
        return (
            "favorite_flipped" in kinds
            and "page_changed" not in kinds
            and "content_changed" not in kinds
        )
    if expect == "selection":
        return "selection_flipped" in kinds
    return False
