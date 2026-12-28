"""Reliable action runtime: relocate, verify, recover. Never blind-taps old coordinates."""

import time
from typing import Callable, Dict, List, Optional, Sequence

import a11y_bridge
from a11y_executor import (
    A11yActionRejected,
    A11yReceiptUncertain,
    check_single_window,
    classify_receipt,
    dispatch_a11y_result,
    favorite_state,
    resolve_click_for_node,
)
from a11y_identity import RelocateError, relocate, resolve_main_scroll, snapshot_identity
from a11y_verify import action_verified, classify_tree, readback_evidence, state_diff
from ui_tree import Node, parse

NON_IDEMPOTENT = frozenset({"favorite", "unfavorite", "submit", "set_text"})
MAX_DUMPS = 3
NO_PROGRESS_LIMIT = 3
DumpFn = Callable[[], Optional[str]]


class ProgressGuard:
    """Count consecutive unverified actions and emit a recovery signal. Never retries."""

    def __init__(self, limit: int = NO_PROGRESS_LIMIT):
        self.limit = max(1, int(limit))
        self.streak = 0

    def observe(self, result: Dict) -> Dict:
        if result.get("verified"):
            self.streak = 0
            return result
        self.streak += 1
        if self.streak >= self.limit:
            result["recovery"] = "no_progress"
            result["retryable"] = False
        return result


def empty_result(**overrides) -> Dict:
    row = {
        "performed": False,
        "verified": False,
        "target": None,
        "before": None,
        "after": None,
        "state_diff": None,
        "error": None,
        "retryable": False,
        "elapsed_ms": 0,
        "evidence": None,
        "recovery": None,
        "receipt": None,
    }
    row.update(overrides)
    return row


def _nodes_from_dump(dump_fn: DumpFn, retries: int = MAX_DUMPS) -> List[Node]:
    last: List[Node] = []
    for _ in range(max(1, retries)):
        xml = dump_fn()
        last = parse(xml or "")
        if last:
            return last
    return last


def execute_click(
    target: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    dump_fn: Optional[DumpFn] = None,
    kind: str = "click",
    expect: str = "page",
) -> Dict:
    """Identity-checked click with one stale relocate. Non-idempotent actions never re-click."""
    t0 = time.perf_counter()
    dump_fn = dump_fn or (lambda: a11y_bridge.dump_xml(retries=1))
    before = list(nodes)
    tree_kind = classify_tree(before, expected_pkg)
    if tree_kind != "ready":
        return empty_result(
            error=tree_kind, elapsed_ms=_ms(t0),
            evidence=readback_evidence(before, expected_pkg),
            recovery="need_fresh_tree" if tree_kind in ("empty_tree", "loading") else "wrong_app",
        )
    try:
        pkg, label, bounds = resolve_click_for_node(
            target, before, width, height, expected_pkg=expected_pkg,
        )
        identity = snapshot_identity(target if target.flag("clickable") else _clickable_parent(target) or target)
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, elapsed_ms=_ms(t0), retryable=False)

    receipt = a11y_bridge.click(pkg, label, bounds, readback=False)
    classified = classify_receipt(receipt)
    relocated = False
    if (not receipt.get("ok")) and receipt.get("error") == "stale_control":
        fresh = _nodes_from_dump(dump_fn)
        try:
            live = relocate(
                identity, fresh, expected_pkg=pkg or expected_pkg, require_clickable=True,
            )
            pkg, label, bounds = resolve_click_for_node(
                live, fresh, width, height, expected_pkg=pkg or expected_pkg,
            )
        except (RelocateError, A11yActionRejected) as exc:
            reason = getattr(exc, "reason", str(exc))
            return empty_result(
                error=reason, target={"label": label, "bounds": list(bounds)},
                elapsed_ms=_ms(t0), retryable=False,
                evidence=readback_evidence(fresh, expected_pkg, before_nodes=before),
                recovery="relocate_failed",
            )
        if kind in NON_IDEMPOTENT:
            # First dispatch never performed; a unique relocate may click once.
            pass
        receipt = a11y_bridge.click(pkg, label, bounds, readback=False)
        classified = classify_receipt(receipt)
        relocated = True
        before = fresh

    try:
        dispatch_a11y_result(receipt)
    except A11yActionRejected as exc:
        return empty_result(
            error=exc.reason, performed=False, elapsed_ms=_ms(t0),
            receipt=classified, retryable=False,
        )
    except A11yReceiptUncertain as exc:
        after = _nodes_from_dump(dump_fn)
        diff = state_diff(before, after, expected_pkg)
        return empty_result(
            performed=None, verified=False, error=exc.reason, retryable=False,
            before=readback_evidence(before, expected_pkg),
            after=readback_evidence(after, expected_pkg, before_nodes=before),
            state_diff=diff, elapsed_ms=_ms(t0), receipt=classified,
            evidence=readback_evidence(after, expected_pkg, before_nodes=before),
            recovery="readback_only",
        )

    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    verified = action_verified(diff, expect=expect)
    recovery = None
    if not verified:
        recovery = "no_progress" if "noise_only" in (diff.get("kinds") or []) else "unverified"
    return empty_result(
        performed=bool(receipt.get("performed")),
        verified=verified,
        target={"package": pkg, "label": label, "bounds": list(bounds), "relocated": relocated},
        before=readback_evidence(before, expected_pkg),
        after=readback_evidence(after, expected_pkg, before_nodes=before),
        state_diff=diff,
        error=None if receipt.get("ok") else receipt.get("error"),
        retryable=False,
        elapsed_ms=_ms(t0),
        evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        recovery=recovery,
        receipt=classified,
    )


def execute_scroll(
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    dump_fn: Optional[DumpFn] = None,
    label: str = "",
    bounds=None,
) -> Dict:
    t0 = time.perf_counter()
    dump_fn = dump_fn or (lambda: a11y_bridge.dump_xml(retries=1))
    before = list(nodes)
    kind = classify_tree(before, expected_pkg)
    if kind != "ready":
        return empty_result(error=kind, elapsed_ms=_ms(t0), recovery="need_fresh_tree")
    try:
        check_single_window(before, expected_pkg)
        target = resolve_main_scroll(
            before, expected_pkg, bounds=bounds, label=label, screen=(width, height),
        )
    except (A11yActionRejected, RelocateError) as exc:
        return empty_result(
            error=getattr(exc, "reason", str(exc)), elapsed_ms=_ms(t0),
            retryable=False, recovery="ambiguous_scroll",
        )
    receipt = a11y_bridge.scroll(
        target.attr.get("package", expected_pkg), "forward",
        label=label, bounds=target.bounds, readback=False,
    )
    classified = classify_receipt(receipt)
    try:
        dispatch_a11y_result(receipt)
    except A11yReceiptUncertain as exc:
        after = _nodes_from_dump(dump_fn)
        return empty_result(
            performed=None, error=exc.reason, retryable=False, receipt=classified,
            state_diff=state_diff(before, after, expected_pkg), elapsed_ms=_ms(t0),
            recovery="readback_only",
        )
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, receipt=classified, elapsed_ms=_ms(t0))
    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    verified = action_verified(diff, expect="scroll")
    return empty_result(
        performed=bool(receipt.get("performed")),
        verified=verified,
        target={"bounds": list(target.bounds), "label": label},
        before=readback_evidence(before, expected_pkg),
        after=readback_evidence(after, expected_pkg, before_nodes=before),
        state_diff=diff,
        retryable=False,
        elapsed_ms=_ms(t0),
        evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        recovery=None if verified else "no_progress",
        receipt=classified,
    )


def execute_back(
    nodes: Sequence[Node],
    *,
    expected_pkg: str = "",
    dump_fn: Optional[DumpFn] = None,
) -> Dict:
    """GLOBAL_ACTION_BACK with page-signature verification. Noise-only changes stay unverified."""
    t0 = time.perf_counter()
    dump_fn = dump_fn or (lambda: a11y_bridge.dump_xml(retries=1))
    before = list(nodes)
    kind = classify_tree(before, expected_pkg)
    if kind == "empty_tree":
        # Cold start may have an empty tree; back is still allowed, but success is never assumed.
        pass
    elif kind == "wrong_app":
        pass
    receipt = a11y_bridge.back(package=expected_pkg, readback=False)
    classified = classify_receipt(receipt)
    try:
        dispatch_a11y_result(receipt)
    except A11yReceiptUncertain as exc:
        after = _nodes_from_dump(dump_fn)
        return empty_result(
            performed=None, error=exc.reason, retryable=False, receipt=classified,
            state_diff=state_diff(before, after, expected_pkg), elapsed_ms=_ms(t0),
            recovery="readback_only",
            evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        )
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, receipt=classified, elapsed_ms=_ms(t0))
    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    verified = action_verified(diff, expect="page")
    after_kind = classify_tree(after, expected_pkg)
    if after_kind in ("empty_tree", "wrong_app"):
        verified = False
    return empty_result(
        performed=bool(receipt.get("performed")),
        verified=verified,
        target={"package": expected_pkg, "action": "back"},
        before=readback_evidence(before, expected_pkg),
        after=readback_evidence(after, expected_pkg, before_nodes=before),
        state_diff=diff,
        retryable=False,
        elapsed_ms=_ms(t0),
        evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        recovery=None if verified else "no_progress",
        receipt=classified,
    )


def execute_input(
    field: Node,
    nodes: Sequence[Node],
    text: str,
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    dump_fn: Optional[DumpFn] = None,
    submit_node: Optional[Node] = None,
) -> Dict:
    """focus -> set_text. Submit is a separate explicit click and is never implied."""
    t0 = time.perf_counter()
    dump_fn = dump_fn or (lambda: a11y_bridge.dump_xml(retries=1))
    before = list(nodes)
    try:
        pkg, label, bounds = resolve_click_for_node(
            field, before, width, height, expected_pkg=expected_pkg,
        )
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, elapsed_ms=_ms(t0))
    focus_receipt = a11y_bridge.focus(pkg, label, bounds, readback=False)
    if not focus_receipt.get("ok"):
        return empty_result(
            error=focus_receipt.get("error") or "focus_failed",
            receipt=classify_receipt(focus_receipt), elapsed_ms=_ms(t0),
        )
    set_receipt = a11y_bridge.set_text(pkg, label, bounds, text, readback=False)
    if not set_receipt.get("ok"):
        return empty_result(
            error=set_receipt.get("error") or "set_text_failed",
            performed=bool(set_receipt.get("performed")),
            receipt=classify_receipt(set_receipt), elapsed_ms=_ms(t0),
            retryable=False,
        )
    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    typed = (diff.get("text_after") or "") == text or text in (diff.get("text_after") or "")
    result = empty_result(
        performed=True,
        verified=typed,
        target={"package": pkg, "label": label, "bounds": list(bounds), "text": text},
        before=readback_evidence(before, expected_pkg),
        after=readback_evidence(after, expected_pkg, before_nodes=before),
        state_diff=diff,
        elapsed_ms=_ms(t0),
        evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        receipt=classify_receipt(set_receipt),
        recovery=None if typed else "unverified",
    )
    if submit_node is not None:
        result["error"] = "submit_not_implied"
        result["verified"] = False
        result["recovery"] = "call_execute_click_for_submit"
    return result


def _clickable_parent(node: Node) -> Optional[Node]:
    cur = node.parent
    while cur is not None:
        if cur.flag("clickable"):
            return cur
        cur = cur.parent
    return None


def _ms(t0: float) -> int:
    return int(round((time.perf_counter() - t0) * 1000))


def favorite_toggle_guard(node: Optional[Node]) -> str:
    """Read-only favorite evidence. Unknown must stop; this helper never clicks."""
    return favorite_state(node)
