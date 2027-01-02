"""Reliable action runtime: relocate, verify, recover. Never blind-taps old coordinates."""

from dataclasses import replace
import re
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
    node_in_tree,
    resolve_blank_editable_rid,
    resolve_click_args,
    resolve_editable_for_node,
)
from a11y_identity import (
    RelocateError,
    content_dict,
    relocate,
    require_same_content,
    can_scroll_outward,
    has_same_bounds_scroll,
    resolve_main_scroll,
    snapshot_content,
    snapshot_identity,
)
from a11y_verify import (
    action_verified,
    classify_tree,
    favorite_transition,
    readback_evidence,
    state_diff,
)
from ui_tree import Node, foreground_package, parse

NON_IDEMPOTENT = frozenset({"favorite", "unfavorite", "submit", "set_text", "ime_enter"})
# Short non-editable field-label prefix kept by apps like Xiaohongshu ("搜索, " -> "搜索, 端侧大模型").
_INPUT_PREFIX_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z]{1,8}[,，:：]\s*$")
MAX_DUMPS = 3
NO_PROGRESS_LIMIT = 3
DumpFn = Callable[[], Optional[str]]
# Called immediately before every native dispatch. Returns a denial reason, or None to allow.
GateFn = Callable[[], Optional[str]]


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


def _denied(gate: Optional[GateFn], t0: float, **overrides) -> Optional[Dict]:
    """Result to return when ``gate`` refuses the next dispatch, else None."""
    reason = gate() if gate is not None else None
    if not reason:
        return None
    return empty_result(**{
        "error": reason, "retryable": False, "recovery": "stop", "elapsed_ms": _ms(t0), **overrides,
    })


def _favorite_node(target: Node) -> Node:
    if favorite_state(target) != "unknown":
        return target
    cur = target.parent
    while cur is not None:
        if favorite_state(cur) != "unknown":
            return cur
        cur = cur.parent
    return target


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
    gate: Optional[GateFn] = None,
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
        check_single_window(before, expected_pkg)
        if not node_in_tree(target, before):
            raise A11yActionRejected("stale_control")
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, elapsed_ms=_ms(t0), retryable=False)
    fav_target = _favorite_node(target) if kind in ("favorite", "unfavorite") else target
    if kind in ("favorite", "unfavorite"):
        state = favorite_state(fav_target)
        if state == "unknown":
            return empty_result(
                error="favorite_unknown", elapsed_ms=_ms(t0), retryable=False,
                evidence=readback_evidence(before, expected_pkg),
            )
        wanted = "saved" if kind == "favorite" else "unsaved"
        content = snapshot_content(before, expected_pkg)
        if not content.known():
            return empty_result(
                error="content_unknown", elapsed_ms=_ms(t0), retryable=False,
                evidence=readback_evidence(before, expected_pkg),
                target={"package": expected_pkg, "content": content_dict(content)},
            )
        if state == wanted:
            return empty_result(
                performed=False, verified=True, error=None, retryable=False,
                elapsed_ms=_ms(t0), recovery="already_in_state",
                evidence=readback_evidence(before, expected_pkg),
                target={"package": expected_pkg, "favorite": state, "content": content_dict(content)},
            )
        target = fav_target
        expect = "favorite"
    try:
        pkg, label, bounds, non_editable = resolve_click_args(
            target, before, width, height, expected_pkg=expected_pkg,
        )
        identity = snapshot_identity(target if target.flag("clickable") else _clickable_parent(target) or target)
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, elapsed_ms=_ms(t0), retryable=False)

    denied = _denied(gate, t0)
    if denied is not None:
        return denied
    receipt = a11y_bridge.click(pkg, label, bounds, readback=False, non_editable=non_editable)
    classified = classify_receipt(receipt)
    relocated = False
    if (not receipt.get("ok")) and receipt.get("error") == "stale_control":
        fresh = _nodes_from_dump(dump_fn)
        try:
            live = relocate(
                identity, fresh, expected_pkg=pkg or expected_pkg, require_clickable=True,
            )
            if kind in ("favorite", "unfavorite"):
                require_same_content(before, fresh, expected_pkg=pkg or expected_pkg)
                live_state = favorite_state(live)
                wanted = "unsaved" if kind == "favorite" else "saved"
                if live_state != wanted:
                    raise RelocateError("semantic_conflict")
            pkg, label, bounds, non_editable = resolve_click_args(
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
        denied = _denied(gate, t0)
        if denied is not None:
            return denied
        receipt = a11y_bridge.click(pkg, label, bounds, readback=False, non_editable=non_editable)
        classified = classify_receipt(receipt)
        relocated = True
        before = fresh
        target = live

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
        verified = False
        if kind in ("favorite", "unfavorite") and classify_tree(after, expected_pkg) == "ready":
            verified = favorite_transition(
                before, after, target, direction=kind, expected_pkg=expected_pkg,
            )
        return empty_result(
            performed=None, verified=verified, error=exc.reason, retryable=False,
            before=readback_evidence(before, expected_pkg),
            after=readback_evidence(after, expected_pkg, before_nodes=before),
            state_diff=diff, elapsed_ms=_ms(t0), receipt=classified,
            evidence=readback_evidence(after, expected_pkg, before_nodes=before),
            recovery="readback_only",
        )

    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    if kind in ("favorite", "unfavorite"):
        verified = (
            classify_tree(after, expected_pkg) == "ready"
            and favorite_transition(
                before, after, target, direction=kind, expected_pkg=expected_pkg,
            )
        )
    else:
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
    gate: Optional[GateFn] = None,
    outward: bool = False,
) -> Dict:
    """Scroll the main container forward. ``outward`` tries the container around a nested pager."""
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
    denied = _denied(gate, t0)
    if denied is not None:
        return denied
    nested = {"innermost": True} if has_same_bounds_scroll(before, target) else {}
    if outward and can_scroll_outward(before, target):
        nested = {"outward": True}
    receipt = a11y_bridge.scroll(
        target.attr.get("package", expected_pkg), "forward",
        label=label, bounds=target.bounds, readback=False,
        **nested,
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
    gate: Optional[GateFn] = None,
) -> Dict:
    """GLOBAL_ACTION_BACK with page-signature verification. Noise-only changes stay unverified."""
    t0 = time.perf_counter()
    dump_fn = dump_fn or (lambda: a11y_bridge.dump_xml(retries=1))
    before = list(nodes)
    denied = _denied(gate, t0)
    if denied is not None:
        return denied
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


def _receipt_lost(receipt: Dict) -> bool:
    classified = classify_receipt(receipt)
    return classified.get("kind") == "lost"


def _input_text_matches(before_text: str, typed_text: str, live_text: str) -> bool:
    """Match exact typed text, or preserve an app's short punctuation-delimited label prefix."""
    if live_text == typed_text:
        return True
    if (
        typed_text
        and before_text
        and _INPUT_PREFIX_RE.fullmatch(before_text)
        and live_text == before_text + typed_text
    ):
        return True
    return False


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
    gate: Optional[GateFn] = None,
) -> Dict:
    """focus -> set_text. Submit is a separate explicit click and is never implied."""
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
    by_rid: Dict[str, str] = {}
    before_text = field.attr.get("text") or ""
    try:
        try:
            pkg, label, bounds = resolve_editable_for_node(
                field, before, width, height, expected_pkg=expected_pkg,
            )
        except A11yActionRejected as exc:
            if exc.reason != "missing_identity":
                raise
            pkg, rid, bounds = resolve_blank_editable_rid(
                field, before, width, height, expected_pkg=expected_pkg,
            )
            label, by_rid = "", {"rid": rid}
        identity = snapshot_identity(field)
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, elapsed_ms=_ms(t0), receipt=None)
    denied = _denied(gate, t0)
    if denied is not None:
        return denied
    focus_receipt = a11y_bridge.focus(pkg, label, bounds, readback=False, **by_rid)
    if not focus_receipt.get("ok"):
        classified = classify_receipt(focus_receipt)
        lost = classified.get("kind") == "lost"
        return empty_result(
            error=focus_receipt.get("error") or "focus_failed",
            performed=None if lost else bool(focus_receipt.get("performed")),
            receipt=classified, elapsed_ms=_ms(t0),
            recovery="readback_only" if lost else None,
            retryable=False,
        )
    denied = _denied(gate, t0, receipt=classify_receipt(focus_receipt), evidence="focused_only")
    if denied is not None:
        return denied
    set_receipt = a11y_bridge.set_text(pkg, label, bounds, text, readback=False, **by_rid)
    classified = classify_receipt(set_receipt)
    if not set_receipt.get("ok"):
        lost = classified.get("kind") == "lost"
        after = _nodes_from_dump(dump_fn) if lost else before
        return empty_result(
            error=set_receipt.get("error") or "set_text_failed",
            performed=None if lost else bool(set_receipt.get("performed")),
            receipt=classified, elapsed_ms=_ms(t0),
            retryable=False,
            recovery="readback_only" if lost else None,
            after=readback_evidence(after, expected_pkg, before_nodes=before) if lost else None,
            evidence=readback_evidence(after, expected_pkg, before_nodes=before) if lost else None,
        )
    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    after_pkg = foreground_package(after) if after else ""
    verified = False
    live = None
    expected_texts = [text]
    if text and before_text and _INPUT_PREFIX_RE.fullmatch(before_text):
        expected_texts.append((before_text + text).strip())
    for cand_text in expected_texts:
        try:
            live = relocate(
                replace(identity, text=cand_text), after,
                expected_pkg=pkg or expected_pkg, require_editable=True,
            )
            break
        except RelocateError:
            live = None
    if (
        classify_tree(after, expected_pkg) == "ready"
        and after_pkg == (expected_pkg or pkg)
        and live is not None
        and _input_text_matches(before_text, text, live.attr.get("text") or "")
    ):
        verified = True
    result = empty_result(
        performed=True,
        verified=verified,
        target={"package": pkg, "label": label, "bounds": list(bounds), "text": text, **by_rid},
        before=readback_evidence(before, expected_pkg),
        after=readback_evidence(after, expected_pkg, before_nodes=before),
        state_diff=diff,
        elapsed_ms=_ms(t0),
        evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        receipt=classified,
        recovery=None if verified else "unverified",
    )
    if submit_node is not None:
        result["error"] = "submit_not_implied"
        result["verified"] = False
        result["recovery"] = "call_execute_click_for_submit"
    return result


def execute_ime_enter(
    field: Node,
    nodes: Sequence[Node],
    width: int,
    height: int,
    *,
    expected_pkg: str = "",
    dump_fn: Optional[DumpFn] = None,
    gate: Optional[GateFn] = None,
) -> Dict:
    """Explicit native ACTION_IME_ENTER on an editable field (bridge v0.3.1+).

    Never implied by execute_input and never falls back to adb shell input.
    """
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
    by_rid: Dict[str, str] = {}
    try:
        try:
            pkg, label, bounds = resolve_editable_for_node(
                field, before, width, height, expected_pkg=expected_pkg,
            )
        except A11yActionRejected as exc:
            if exc.reason != "missing_identity":
                raise
            pkg, rid, bounds = resolve_blank_editable_rid(
                field, before, width, height, expected_pkg=expected_pkg,
            )
            label, by_rid = "", {"rid": rid}
    except A11yActionRejected as exc:
        return empty_result(error=exc.reason, elapsed_ms=_ms(t0), receipt=None)
    denied = _denied(gate, t0)
    if denied is not None:
        return denied
    receipt = a11y_bridge.ime_enter(pkg, label, bounds, readback=False, **by_rid)
    classified = classify_receipt(receipt)
    if not receipt.get("ok"):
        lost = classified.get("kind") == "lost"
        after = _nodes_from_dump(dump_fn) if lost else before
        return empty_result(
            error=receipt.get("error") or "ime_enter_failed",
            performed=None if lost else bool(receipt.get("performed")),
            receipt=classified, elapsed_ms=_ms(t0),
            retryable=False,
            recovery="readback_only" if lost else None,
            after=readback_evidence(after, expected_pkg, before_nodes=before) if lost else None,
            evidence=readback_evidence(after, expected_pkg, before_nodes=before) if lost else None,
        )
    after = _nodes_from_dump(dump_fn)
    diff = state_diff(before, after, expected_pkg)
    after_kind = classify_tree(after, expected_pkg)
    kinds = set(diff.get("kinds") or ())
    verified = (
        after_kind == "ready"
        and "noise_only" not in kinds
        and (action_verified(diff, expect="page") or "content_changed" in kinds)
    )
    return empty_result(
        performed=bool(receipt.get("performed")),
        verified=verified,
        target={"package": pkg, "label": label, "bounds": list(bounds), "action": "ime_enter", **by_rid},
        before=readback_evidence(before, expected_pkg),
        after=readback_evidence(after, expected_pkg, before_nodes=before),
        state_diff=diff,
        retryable=False,
        elapsed_ms=_ms(t0),
        evidence=readback_evidence(after, expected_pkg, before_nodes=before),
        recovery=None if verified else "no_progress",
        receipt=classified,
    )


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
