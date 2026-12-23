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
"""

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
})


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
    for key in ("text", "content-desc"):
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
    """Bind `target` (or its smallest clickable ancestor/self) to a unique `(pkg, label, bounds)`."""
    pkg = check_single_window(nodes, expected_pkg)
    clickables = _clickable_nodes(nodes, pkg)
    if not clickables:
        raise A11yActionRejected("not_clickable")

    # Resolve target to clickable self or smallest clickable ancestor containing target's center.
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
        if chosen is None:
            cx, cy = target.center
            containing = [
                c for c in candidates(nodes, width, height)
                if c.attr.get("package") == pkg and c.flag("clickable") and c.contains(cx, cy)
            ]
            if containing:
                chosen = min(containing, key=lambda c: c.area)
    if chosen is None or not chosen.flag("clickable"):
        raise A11yActionRejected("not_clickable")
    if chosen.flag("password"):
        raise A11yActionRejected("password_blocked")

    cand_labels = _node_all_labels(chosen)
    if preferred_label and preferred_label in cand_labels:
        cand_labels = [preferred_label] + [x for x in cand_labels if x != preferred_label]

    for lbl in cand_labels:
        holders = [c for c in clickables if lbl in _node_all_labels(c)]
        if len(holders) == 1 and holders[0] is chosen:
            return pkg, lbl, chosen.bounds

    if not cand_labels:
        raise A11yActionRejected("missing_identity")
    raise A11yActionRejected("ambiguous_target")


def resolve_click_at_point(
    nodes: Sequence[Node],
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """Bind `(x, y)` center point from `run_task` to a unique clickable `(pkg, label, bounds)`."""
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
    return resolve_click_for_node(target, nodes, width, height, expected_pkg=pkg)


def dispatch_a11y_result(res: Dict) -> Dict:
    """Interpret `a11y_bridge` action receipt under Hybrid zero-repeat rules."""
    if res.get("ok"):
        # Includes `status == "unconfirmed"` (performed=True, changed=False): do NOT re-click.
        return res
    err = str(res.get("error") or "not_ok")
    if not res.get("performed") and err in REJECTED_ERRORS:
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
    pkg, label, bounds = resolve_click_for_node(
        target, nodes, width, height, expected_pkg=expected_pkg, preferred_label=preferred_label,
    )
    res = a11y_bridge.click(pkg, label, bounds, readback=readback)
    return dispatch_a11y_result(res)


def scroll_nodes_a11y(
    nodes: Sequence[Node],
    expected_pkg: str = "",
    *,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    direction: str = "forward",
    readback: bool = False,
) -> Dict:
    pkg = check_single_window(nodes, expected_pkg)
    scrollables = [
        n for n in nodes
        if n.attr.get("package") == pkg and n.flag("enabled") and n.flag("scrollable") and n.area > 0
    ]
    if not scrollables:
        raise A11yActionRejected("target_missing")
    target_bounds = bounds
    if target_bounds is None:
        chosen = max(scrollables, key=lambda n: n.area)
        target_bounds = chosen.bounds
    matching = [n for n in scrollables if n.bounds == target_bounds]
    if len(matching) != 1:
        raise A11yActionRejected("ambiguous_target" if len(matching) > 1 else "target_missing")
    res = a11y_bridge.scroll(pkg, direction, bounds=target_bounds, readback=readback)
    return dispatch_a11y_result(res)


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
        pkg, label, bounds = resolve_click_at_point(
            self.latest_nodes, x, y, self.width, self.height,
        )
        res = a11y_bridge.click(pkg, label, bounds, readback=False)
        return dispatch_a11y_result(res)

    def scroll_bounds(self, bounds: Tuple[int, int, int, int]) -> Dict:
        return scroll_nodes_a11y(self.latest_nodes, bounds=bounds, direction="forward", readback=False)

    def back(self) -> Dict:
        pkg = foreground_package(self.latest_nodes) if self.latest_nodes else ""
        return back_a11y(pkg, readback=False)
