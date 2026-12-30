"""Identity-checked execution adapter for `a11y_bridge` v0.2.x.

Bridges `task_agent.py`, `hybrid_agent.py`, `demo_auto_tap.py`, and `social_agent.py`
to `a11y_bridge.dump_xml / click / scroll / back` under strict Hybrid invariants:
  - Never mixes `uiautomator dump` with `a11y_bridge`.
  - Never falls back to `adb shell input tap/swipe/keyevent`.
  - Resolves a unique `(package, label, bounds)` clickable control in the active window
    before dispatching `ACTION_CLICK`.
  - Treats `status == "unconfirmed"` (`ok=True, performed=True, changed=False`) as a
    single completed dispatch whose outcome must be judged by re-reading the tree,
    never by re-clicking.
  - Distinguishes receipt fields `performed` and `changed` from a verified control
    state. A favorite count, `checked`, or a UI event is never proof of save.
"""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import a11y_bridge
from ui_tree import Node, candidates, foreground_package, parse

REJECTED_ERRORS = frozenset({
    "missing_identity",
    "ambiguous_target",
    "stale_control",
    "mixed_window",
    "package_mismatch",
    "target_missing",
    "not_clickable",
    "not_enabled",
    "password_blocked",
    "action_rejected",
    "bad_action_id",
    "bad_direction",
    "no_root",
    "unbound_target",
    "not_editable",
    "not_focusable",
    "unknown_command",
    "semantic_conflict",
    "favorite_unknown",
    "already_in_state",
    "content_unknown",
    "content_changed",
})

# Whole-label favorite-control patterns. Substrings such as 未选中 / 未收藏 are not enough:
# follow/like buttons and captions can contain those words. Counts and bare selected
# state stay unknown. checked/selected flags are ignored.
_COUNT = r"[\d.万亿wWkK+\s]*"
_BTN = r"(?:[,，\s]*按钮)?"
_FAVORITE_SAVED = re.compile(
    rf"^(?:已选中[,，\s]*)?(?:已收藏|取消收藏){_COUNT}{_BTN}$"
    rf"|^已选中[,，\s]*收藏{_COUNT}{_BTN}$"
)
_FAVORITE_UNSAVED = re.compile(
    rf"^未收藏{_COUNT}{_BTN}$"
    rf"|^未选中[,，\s]*收藏{_COUNT}{_BTN}$"
)


class A11yActionRejected(RuntimeError):
    """Target identity check failed BEFORE any native action was performed."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class A11yReceiptUncertain(OSError):
    """Transport lost or timed out; action may have executed and must ONLY be re-observed."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _clickable_nodes(nodes: Sequence[Node], pkg: str) -> List[Node]:
    return [
        n for n in nodes
        if n.attr.get("package") == pkg and n.flag("enabled") and n.flag("clickable") and n.area > 0
    ]


def _node_all_labels(node: Node) -> List[str]:
    """Exact trimmed labels exposed on self + non-actionable descendants (mirrors Java ActionExecutor)."""
    out: List[str] = []
    for key in ("text", "content-desc", "hint"):
        raw = node.attr.get(key, "")
        if raw:
            out.append(raw)
        trimmed = raw.strip()
        if trimmed and trimmed not in out:
            out.append(trimmed)
    for lbl in node.labels():
        if lbl and lbl not in out:
            out.append(lbl)
    return out


def _is_editable(node: Node) -> bool:
    return node.flag("editable") or "EditText" in node.attr.get("class", "")


def node_in_tree(target: Node, nodes: Sequence[Node]) -> bool:
    return any(n is target for n in nodes)


def check_single_window(nodes: Sequence[Node], expected_pkg: str = "") -> str:
    """Verify active tree belongs to a single foreground package (no foreign window mix)."""
    pkgs = {
        n.attr.get("package", "")
        for n in nodes
        if n.area > 0 and n.attr.get("package", "") not in ("", "com.android.systemui")
    }
    if len(pkgs) > 1:
        raise A11yActionRejected("mixed_window")
    pkg = next(iter(pkgs), "") or foreground_package(nodes)
    if expected_pkg and pkg and pkg != expected_pkg:
        raise A11yActionRejected("package_mismatch")
    if not pkg:
        raise A11yActionRejected("no_root")
    return pkg


def resolve_click_for_node(
    target: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    preferred_label: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """`(pkg, label, bounds)` from :func:`resolve_click_args`."""
    return resolve_click_args(
        target, nodes, width, height, expected_pkg=expected_pkg, preferred_label=preferred_label,
    )[:3]


def resolve_click_args(
    target: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    preferred_label: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int], bool]:
    """Bind `target` (or its smallest clickable ancestor/self) to a unique control.

    Returns ``(pkg, label, bounds, non_editable)``. ``non_editable`` is True when the resolved
    control is not a text field; text fields holding the same label are then not competitors, and
    the bridge must be told so. Two non-editable controls with the same label stay ambiguous.

    ``target`` must belong to ``nodes``. An old node from a previous dump cannot be
    rebound by center-coordinate containment.
    """
    pkg = check_single_window(nodes, expected_pkg)
    if not node_in_tree(target, nodes):
        raise A11yActionRejected("stale_control")
    clickables = _clickable_nodes(nodes, pkg)
    if not clickables:
        raise A11yActionRejected("not_clickable")

    # Resolve target to clickable self or smallest clickable ancestor. Coordinate
    # containment is allowed only for a live node that is already in this tree.
    chosen: Optional[Node] = None
    if target in clickables:
        chosen = target
    else:
        cur = target.parent
        while cur is not None:
            if cur in clickables:
                chosen = cur
                break
            cur = cur.parent
        # No geometric fallback: overlapping unrelated clickables must not be authorized.
    if chosen is None or not chosen.flag("clickable"):
        raise A11yActionRejected("not_clickable")
    if chosen.flag("password"):
        raise A11yActionRejected("password_blocked")

    non_editable = not _is_editable(chosen)
    if non_editable:
        clickables = [c for c in clickables if not _is_editable(c)]

    cand_labels = _node_all_labels(chosen)
    if preferred_label and preferred_label in cand_labels:
        cand_labels = [preferred_label] + [x for x in cand_labels if x != preferred_label]

    for lbl in cand_labels:
        holders = [c for c in clickables if lbl in _node_all_labels(c)]
        if len(holders) == 1 and holders[0] is chosen:
            return pkg, lbl, chosen.bounds, non_editable

    if not cand_labels:
        raise A11yActionRejected("missing_identity")
    raise A11yActionRejected("ambiguous_target")


def resolve_editable_for_node(
    target: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    preferred_label: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """Bind a live editable field. Ordinary buttons and stale nodes are rejected."""
    pkg = check_single_window(nodes, expected_pkg)
    if not node_in_tree(target, nodes):
        raise A11yActionRejected("stale_control")
    chosen = target if _is_editable(target) else None
    if chosen is None:
        cur = target.parent
        while cur is not None:
            if _is_editable(cur):
                chosen = cur
                break
            cur = cur.parent
    if chosen is None or not _is_editable(chosen):
        raise A11yActionRejected("not_editable")
    if chosen.flag("password"):
        raise A11yActionRejected("password_blocked")
    if not chosen.flag("enabled") or chosen.area <= 0:
        raise A11yActionRejected("not_enabled")

    editables = [
        n for n in nodes
        if n.attr.get("package") == pkg and n.flag("enabled") and _is_editable(n) and n.area > 0
    ]
    cand_labels = _node_all_labels(chosen)
    if preferred_label and preferred_label in cand_labels:
        cand_labels = [preferred_label] + [x for x in cand_labels if x != preferred_label]
    for lbl in cand_labels:
        holders = [c for c in editables if lbl in _node_all_labels(c)]
        if len(holders) == 1 and holders[0] is chosen:
            return pkg, lbl, chosen.bounds
    if not cand_labels:
        raise A11yActionRejected("missing_identity")
    raise A11yActionRejected("ambiguous_target")


def resolve_blank_editable_rid(
    target: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """Bind an editable field with no label to ``(pkg, resource-id, bounds)``.

    For ``focus`` and ``set_text`` only; clicks never use a resource-id. The id must be unique
    among all nodes of the package, including ones that cannot take text.
    """
    try:
        resolve_editable_for_node(target, nodes, width, height, expected_pkg=expected_pkg)
    except A11yActionRejected as exc:
        # missing_identity is raised last, so window, password and enabled checks have passed.
        if exc.reason != "missing_identity":
            raise
    else:
        raise A11yActionRejected("semantic_conflict")  # it has a label, so that must be used
    rid = target.attr.get("resource-id", "").strip()
    if not rid or not _is_editable(target):
        raise A11yActionRejected("missing_identity")
    pkg = target.attr.get("package", "")
    if sum(n.attr.get("package") == pkg and n.attr.get("resource-id", "").strip() == rid for n in nodes) != 1:
        raise A11yActionRejected("ambiguous_target")
    return pkg, rid, target.bounds


def resolve_click_at_point_args(
    nodes: Sequence[Node],
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int], bool]:
    """Bind `(x, y)` center point from `run_task` to unique :func:`resolve_click_args`."""
    pkg = check_single_window(nodes, expected_pkg)
    cands = [
        c for c in candidates(nodes, width, height)
        if c.attr.get("package") == pkg and c.flag("clickable")
    ]
    exact_center = [c for c in cands if c.center == (x, y)]
    if len(exact_center) == 1:
        target = exact_center[0]
    elif len(exact_center) > 1:
        raise A11yActionRejected("ambiguous_target")
    else:
        inside = [c for c in cands if c.contains(x, y)]
        if not inside:
            raise A11yActionRejected("unbound_target")
        target = min(inside, key=lambda c: c.area)
    return resolve_click_args(target, nodes, width, height, expected_pkg=pkg)


def resolve_click_at_point(
    nodes: Sequence[Node],
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """`(pkg, label, bounds)` from :func:`resolve_click_at_point_args`."""
    return resolve_click_at_point_args(nodes, x, y, width, height, expected_pkg=expected_pkg)[:3]


def classify_receipt(res: Dict) -> Dict:
    """Split a bridge receipt into performed / changed / verified.

    ``verified`` is always False here: only a fresh tree with explicit semantics
    can confirm a control state. Transport loss leaves performed and changed unknown.
    """
    err = None if res.get("ok") else str(res.get("error") or "not_ok")
    lost = (not res.get("ok")) and err not in REJECTED_ERRORS
    if lost:
        performed: Optional[bool] = None
        changed: Optional[bool] = None
        kind = "lost"
    elif not res.get("ok"):
        performed = bool(res.get("performed"))
        changed = bool(res.get("changed"))
        kind = "rejected"
    else:
        performed = bool(res.get("performed"))
        changed = bool(res.get("changed"))
        if res.get("duplicate"):
            kind = "duplicate"
        elif performed and not changed:
            kind = "performed_unconfirmed"
        elif performed and changed:
            kind = "performed_changed"
        else:
            kind = "not_performed"
    return {
        "kind": kind,
        "performed": performed,
        "changed": changed,
        "verified": False,
        "duplicate": bool(res.get("duplicate")),
        "error": err,
        "action_id": res.get("action_id"),
    }


def dispatch_a11y_result(res: Dict) -> Dict:
    """Interpret `a11y_bridge` action receipt under Hybrid zero-repeat rules."""
    receipt = classify_receipt(res)
    out = dict(res)
    out["receipt"] = receipt
    if res.get("ok"):
        # Includes `status == "unconfirmed"` (performed=True, changed=False): do NOT re-click.
        # `changed=True` still does not verify a favorite or other toggle.
        return out
    err = str(res.get("error") or "not_ok")
    if receipt["kind"] == "rejected" and not res.get("performed") and err in REJECTED_ERRORS:
        raise A11yActionRejected(err)
    raise A11yReceiptUncertain(err)


def click_node_a11y(
    target: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    preferred_label: str = "",
    readback: bool = False,
) -> Dict:
    pkg, label, bounds, non_editable = resolve_click_args(
        target, nodes, width, height, expected_pkg=expected_pkg, preferred_label=preferred_label,
    )
    res = a11y_bridge.click(pkg, label, bounds, readback=readback, non_editable=non_editable)
    return dispatch_a11y_result(res)


def _scroll_label_hits(nodes: Sequence[Node], label: str) -> List[Node]:
    if not label:
        return list(nodes)
    return [n for n in nodes if label in _node_all_labels(n)]


def resolve_scroll_target(
    nodes: Sequence[Node],
    expected_pkg: str = "",
    *,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    label: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """Bind a unique scrollable. Same-bounds pagers need a unique label or they are rejected."""
    pkg = check_single_window(nodes, expected_pkg)
    scrollables = [
        n for n in nodes
        if n.attr.get("package") == pkg and n.flag("enabled") and n.flag("scrollable") and n.area > 0
    ]
    if not scrollables:
        raise A11yActionRejected("target_missing")
    pool = list(scrollables)
    if bounds is not None:
        pool = [n for n in pool if n.bounds == bounds]
        if not pool:
            raise A11yActionRejected("target_missing")
    elif not label:
        max_area = max(n.area for n in pool)
        pool = [n for n in pool if n.area == max_area]
    if label:
        labelled = _scroll_label_hits(pool, label)
        if not labelled:
            raise A11yActionRejected("target_missing")
        pool = labelled
    if len(pool) != 1:
        raise A11yActionRejected("ambiguous_target")
    return pkg, label, pool[0].bounds


def scroll_nodes_a11y(
    nodes: Sequence[Node],
    expected_pkg: str = "",
    *,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    label: str = "",
    direction: str = "forward",
    readback: bool = False,
) -> Dict:
    pkg, resolved_label, target_bounds = resolve_scroll_target(
        nodes, expected_pkg, bounds=bounds, label=label,
    )
    scroll_args = {"bounds": target_bounds, "readback": readback}
    if resolved_label:
        scroll_args["label"] = resolved_label
    res = a11y_bridge.scroll(pkg, direction, **scroll_args)
    return dispatch_a11y_result(res)


def _favorite_control_labels(node: Node) -> List[str]:
    """Labels that can identify this clickable favorite control, not nearby captions."""
    out: List[str] = []
    for key in ("text", "content-desc"):
        value = node.attr.get(key, "").strip()
        if value and value not in out:
            out.append(value)
    for child in node.children:
        if child.actionable:
            continue
        for key in ("text", "content-desc"):
            value = child.attr.get(key, "").strip()
            if value and value not in out:
                out.append(value)
    return out


def favorite_state(node: Optional[Node]) -> str:
    """Tri-state favorite evidence from a complete favorite-control label.

    Returns ``saved`` / ``unsaved`` / ``unknown``. The node must be clickable and at
    least one of its own or direct non-actionable child labels must fully match a
    favorite pattern such as ``未收藏`` or ``未选中，收藏25，按钮``. Bare ``未选中``,
    ``已选中``, follow/like labels, caption text, counts, ``checked`` and ``selected``
    stay unknown. This helper never clicks.
    """
    if node is None or not node.flag("clickable") or not node.flag("enabled") or node.area <= 0:
        return "unknown"
    saved = False
    unsaved = False
    for label in _favorite_control_labels(node):
        if _FAVORITE_SAVED.fullmatch(label):
            saved = True
        elif _FAVORITE_UNSAVED.fullmatch(label):
            unsaved = True
    if saved and unsaved:
        return "unknown"
    if saved:
        return "saved"
    if unsaved:
        return "unsaved"
    return "unknown"


def back_a11y(expected_pkg: str = "", *, readback: bool = False) -> Dict:
    res = a11y_bridge.back(package=expected_pkg, readback=readback)
    return dispatch_a11y_result(res)


class A11ySession:
    """Stateful `a11y_bridge` session binding `read`, `tap`, `scroll`, and `back` for `run_task`."""

    def __init__(self, width: int, height: int, *, dump_retries: int = 2):
        self.width = width
        self.height = height
        self.dump_retries = dump_retries
        self.latest_nodes: List[Node] = []

    def dump_xml(self) -> Optional[str]:
        return a11y_bridge.dump_xml(retries=self.dump_retries, windows="active", fresh=True)

    def read_nodes(self) -> List[Node]:
        xml = self.dump_xml()
        self.latest_nodes = parse(xml or "")
        return self.latest_nodes

    def tap_xy(self, x: int, y: int) -> Dict:
        pkg, label, bounds, non_editable = resolve_click_at_point_args(
            self.latest_nodes, x, y, self.width, self.height,
        )
        res = a11y_bridge.click(pkg, label, bounds, readback=False, non_editable=non_editable)
        return dispatch_a11y_result(res)

    def scroll_bounds(self, bounds: Tuple[int, int, int, int]) -> Dict:
        return scroll_nodes_a11y(self.latest_nodes, bounds=bounds, direction="forward", readback=False)

    def back(self) -> Dict:
        pkg = foreground_package(self.latest_nodes) if self.latest_nodes else ""
        return back_a11y(pkg, readback=False)
