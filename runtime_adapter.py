"""Connects planner_frontend to a11y_runtime and permission_guard.

The planner proposes one action from a tree that is several seconds old by the time the LLM
answers. This adapter re-reads the screen, finds the same control again, and dispatches at most
once through a11y_runtime. It never sends `adb shell input` taps, swipes or key events.

Per step, `run_task_loop` calls `prepare_step` (permission snapshot and rule-based recovery),
then the LLM, then `execute_action` or `verify_done`. See ADAPTER_CONTRACT.md.
"""

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import a11y_bridge
import a11y_runtime
import ui_tree
from a11y_executor import favorite_state
from a11y_identity import (
    ContentIdentity,
    RelocateError,
    relocate,
    require_same_content,
    snapshot_content,
    snapshot_identity,
)
from a11y_verify import classify_tree, favorite_identity_key, page_signature
from permission_guard import HARD_BLOCKED_ACTIONS, PermissionGuard
from scripts.exp_a11y_tree_planner import (
    _SAVE_GOAL_KEYWORDS, DonePolicy, _extract_quoted_terms, is_home_package, make_done_verifier,
)
from ui_tree import Node, foreground_package, parse

PLANNER_ACTIONS = frozenset({"click", "type", "swipe_up", "back"})
# Errors that end the task instead of being replanned.
STOP_ERRORS = frozenset({"permission_revoked", "execution_disabled", "unknown_command"})
PROGRESS_KINDS = frozenset({
    "page_changed", "content_changed", "scroll_changed", "text_changed",
    "favorite_flipped", "selection_flipped", "control_state_changed",
})
READY_POLLS = 4

_PACKAGE = re.compile(r"[A-Za-z][\w]*(?:\.[A-Za-z][\w]*)+")
_COMPONENT = re.compile(r"[\w.]+/[\w.$]+")

# --- control semantics -----------------------------------------------------------------
# The planner only says "click", so consequential controls are recognised by their label.
_COUNT = r"[\d.,万亿wWkK+\s]*"


def _whole_label(body: str) -> "re.Pattern[str]":
    return re.compile(
        rf"(?:(?:已|未)选中[,，\s]*)?(?:{body}){_COUNT}(?:[,，\s]*按钮)?", re.IGNORECASE,
    )


_BLOCKED_CONTROLS = {
    "comment": _whole_label(r"(?:写|发|发表|查看|全部)?评论|回复|(?:add (?:a )?)?comments?|reply"),
    "post": _whole_label(r"发布|发表|发帖|发送|转发|post|publish|send|repost"),
    "message": _whole_label(r"(?:发)?私信|发消息|发信息|(?:send )?message|dm"),
    "follow": _whole_label(r"\+?\s*关注|已关注|取消关注|互相关注|回关|\+?\s*(?:un)?follow(?:ing)?"),
    "purchase": _whole_label(
        r"(?:立即|马上|去)?(?:购买|抢购|支付|付款|结算|下单)|加入购物车"
        r"|buy(?: now)?|purchase|pay(?: now)?|checkout|add to cart"
    ),
    "order": _whole_label(r"提交订单|place order"),
}
_BLOCKED_FIELDS = {
    "comment": re.compile(r"评论|说点|弹幕|回复|comment|reply", re.IGNORECASE),
    "message": re.compile(r"发消息|发信息|私信|message", re.IGNORECASE),
}
# A field with no label can still be typed into by resource-id, so its id is the only clue left.
_BLOCKED_FIELD_IDS = {
    "comment": re.compile(r"comment|reply|danmaku|danmu|barrage", re.IGNORECASE),
    "message": re.compile(r"message|chat|(?:^|_)(?:msg|im|dm)(?:_|$)", re.IGNORECASE),
}
_BOOKMARK_WORD = re.compile(r"收藏|\b(?:bookmark|favou?rite|save|star)(?:d|ed|red)?\b", re.IGNORECASE)
_BOOKMARK_NAVIGATION = re.compile(r"我的收藏|收藏(?:夹|列表|内容)|(?:my )?(?:bookmarks|favou?rites)", re.IGNORECASE)
_SUBMIT_LABELS = frozenset({"搜索", "查询", "提交", "search", "submit"})


def _is_editable_node(node: Node) -> bool:
    return node.flag("editable") or "EditText" in (node.attr.get("class") or "")


def _has_submit_label(nodes: Sequence[Node], pkg: str, *, clickable: bool) -> bool:
    for n in nodes:
        if n.attr.get("package") != pkg or not n.flag("enabled") or _is_editable_node(n):
            continue
        if n.flag("clickable") != clickable:
            continue
        if any(lbl.strip().lower() in _SUBMIT_LABELS for lbl in _control_labels(n)):
            return True
    return False


def _search_ime_enter_field(live: Node, fresh: Sequence[Node], pkg: str) -> Optional[Node]:
    """Return ``live`` when a click on it means "submit this search", else None.

    ``live`` must be the only focused, filled, non-blocked text field, on a screen whose submit
    label is passive (e.g. Douyin's non-clickable '搜索' TextView). Never triggers for
    comment/message/password fields and never runs during `type`.
    """
    if _has_submit_label(fresh, pkg, clickable=True) or not _has_submit_label(fresh, pkg, clickable=False):
        return None
    fields = [
        n for n in fresh
        if n.attr.get("package") == pkg
        and n.flag("enabled")
        and not n.flag("password")
        and _is_editable_node(n)
        and n.flag("focused")
        and (n.attr.get("text") or "").strip()
        and classify_input(n) == "type"
    ]
    return live if len(fields) == 1 and fields[0] is live else None


# A caption cut short on an opened page: `… 好多人在自... 展开`.
_CUT_SHORT = re.compile(r"\s*(?:\.{3}|…)\s*(?:展开|全文|查看全文|more)?\s*$", re.IGNORECASE)
MIN_CAPTION_MATCH = 12  # characters; shorter openings are shared by unrelated posts


def _full_caption(card_labels: Sequence[str], nodes: Sequence[Node]) -> str:
    """The card's own label that a shortened text on this page is the beginning of, or ""."""
    def squeeze(text: str) -> str:
        return re.sub(r"\s+", "", text)
    full = [(squeeze(v), v) for v in card_labels]
    for n in nodes:
        if _is_editable_node(n):
            continue
        for text in (n.attr.get("text") or "", n.attr.get("content-desc") or ""):
            start = squeeze(_CUT_SHORT.sub("", text))
            if _CUT_SHORT.search(text) and len(start) >= MIN_CAPTION_MATCH:
                found = {v for short, v in full if short.startswith(start)}
                if len(found) == 1:
                    return found.pop()
    return ""


def _suggestion_row(field: Node, fresh: Sequence[Node], pkg: str) -> Optional[Node]:
    """The unique clickable row that says exactly what ``field`` says, and nothing else."""
    query = field.attr["text"].strip()
    rows = [
        n for n in fresh
        if n.attr.get("package") == pkg and n.flag("enabled") and n.flag("clickable") and n.area > 0
        and not _is_editable_node(n) and n.labels() == [query] and classify_click(n) == "click"
    ]
    return rows[0] if len(rows) == 1 else None


def _control_labels(node: Node) -> List[str]:
    own = [node.attr.get(k, "").strip() for k in ("text", "content-desc", "hint")]
    own = [v for v in own if v]
    inner = [v for v in node.labels() if v not in own and not re.fullmatch(_COUNT, v)]
    # A small button often keeps its label on a child. A result card also has child labels such as
    # "评论 33", but many of them, and those describe the content rather than the control.
    return own + (inner if len(inner) <= 2 else [])


def classify_click(node: Node) -> str:
    """`click`, `favorite`, or a hard-blocked action name. Uncertain controls lean to refusal."""
    labels = _control_labels(node)
    for kind, pattern in _BLOCKED_CONTROLS.items():
        if any(pattern.fullmatch(v) for v in labels):
            return kind
    if favorite_state(node) != "unknown":
        return "favorite"
    for v in labels:
        if len(v) <= 16 and _BOOKMARK_WORD.search(v) and not _BOOKMARK_NAVIGATION.fullmatch(v):
            return "favorite"  # a11y_runtime then refuses with favorite_unknown
    return "click"


def classify_input(node: Node) -> str:
    text = " ".join(node.attr.get(k, "") for k in ("hint", "content-desc")).strip()
    text = text or node.attr.get("text", "")
    for kind, pattern in _BLOCKED_FIELDS.items():
        if pattern.search(text):
            return kind
    if not text.strip():
        name = node.attr.get("resource-id", "").rpartition("/")[2]
        for kind, pattern in _BLOCKED_FIELD_IDS.items():
            if pattern.search(name):
                return kind
    return "type"


def launch_package(package: str) -> bool:
    """Open an app's launcher activity by explicit component. No input events are injected."""
    if not _PACKAGE.fullmatch(package or ""):
        return False
    out = ui_tree.adb(
        "shell", "cmd", "package", "resolve-activity", "--brief",
        "-c", "android.intent.category.LAUNCHER", package, timeout=10,
    ).decode("utf-8", "replace")
    component = (out.strip().splitlines() or [""])[-1].strip()
    if not _COMPONENT.fullmatch(component) or not component.startswith(package + "/"):
        return False
    # Single quotes: the device shell would otherwise expand `$` in inner-class names.
    ui_tree.adb("shell", "am", "start", "-n", f"'{component}'", timeout=10)
    return True


class A11yRuntimeAdapter:
    """One instance per task. Implements scripts.exp_a11y_tree_planner.C09ExecutionAdapter."""

    def __init__(
        self,
        guard: PermissionGuard,  # or voice_bridge.VoicePermissionAdapter
        *,
        target_package: str = "",
        allowed_packages: Sequence[str] = (),
        home_packages: Sequence[str] = (),
        execution_enabled: bool = False,
        failure_limit: int = a11y_runtime.NO_PROGRESS_LIMIT,
        settle_s: float = 0.8,
        launch_fn: Callable[[str], bool] = launch_package,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ):
        self.guard = guard
        self.target_package = target_package
        # Without a target or allow-list, any app is accepted and wrong_app is never raised.
        self.allowed = frozenset(p for p in (target_package, *allowed_packages) if p)
        self.home_packages = frozenset(home_packages)
        self.execution_enabled = execution_enabled
        self.failure_limit = max(1, int(failure_limit))
        self.settle_s = settle_s
        self.events: List[Dict[str, Any]] = []
        self._launch = launch_fn
        self._sleep = sleep_fn or time.sleep
        self._version = guard.version
        self._plan_id = getattr(guard, "plan_id", None)
        self._last_dump_at: Optional[float] = None
        self._planned_at: Optional[float] = None
        self._reset_timing()
        self._proposal_open = False
        self._failures = 0
        self._used_rungs: set = set()
        self._open_replan: Optional[Dict[str, Any]] = None
        self._scroll_outward = False  # the last swipe moved nothing, so try the container around it
        self._uncertain: set = set()
        self._bookmark_unresolved = False
        self._bookmarked: Optional[ContentIdentity] = None
        self._query = ""  # last text this run typed and saw land
        self._opened_card: Tuple[str, ...] = ()  # labels of the last card tapped on that query's results

    # ---------------------------------------------------------------- tree access

    def dump_active_tree(self, *, retries: int = 3) -> Optional[str]:
        self._last_dump_at = time.perf_counter()
        return a11y_bridge.dump_xml(retries=retries, windows="active", fresh=True)

    def _read(self) -> List[Node]:
        return parse(self.dump_active_tree(retries=3) or "")

    def _settled_dump(self) -> Optional[str]:
        """Dump used by a11y_runtime after a dispatch, once the UI has had time to react."""
        self._end_dispatch()
        t0 = time.perf_counter()
        self._sleep(self.settle_s)
        xml = self.dump_active_tree(retries=1)
        self._stage["settle"] += time.perf_counter() - t0
        return xml

    def _problem(self, nodes: Sequence[Node], expected_pkg: str = "") -> str:
        kind = classify_tree(nodes, expected_pkg)
        if kind != "ready":
            return kind
        if self.allowed and foreground_package(nodes) not in self.allowed:
            return "wrong_app"
        return ""

    def _wait_ready(self, nodes: Sequence[Node], *, expected_pkg: str = "") -> List[Node]:
        """Poll until usable. ``expected_pkg`` waits for that app, not just any allowed one."""
        nodes = list(nodes)
        for _ in range(READY_POLLS):
            if not self._problem(nodes, expected_pkg):
                break
            self._sleep(self.settle_s)
            nodes = self._read()
        return nodes

    def _is_home(self, pkg: str) -> bool:
        return pkg in self.home_packages or is_home_package(pkg)

    # ---------------------------------------------------------------- timing

    def _reset_timing(self) -> None:
        self._stage = {"reread": 0.0, "dispatch": 0.0, "settle": 0.0}
        self._dispatching_since: Optional[float] = None
        self._first_dispatch_at: Optional[float] = None

    def _end_dispatch(self) -> None:
        if self._dispatching_since is not None:
            self._stage["dispatch"] += time.perf_counter() - self._dispatching_since
            self._dispatching_since = None

    # ---------------------------------------------------------------- permission

    def _gate(self, action: str) -> Callable[[], Optional[str]]:
        """Check run by a11y_runtime right before each bridge call, against the planned version."""
        version = self._version

        def check() -> Optional[str]:
            self._end_dispatch()
            allowed, reason = self.guard.check_dispatch(action, version)
            if not allowed:
                return reason
            # The bridge call follows at once, so this also starts the dispatch timer.
            self._dispatching_since = time.perf_counter()
            self._first_dispatch_at = self._first_dispatch_at or self._dispatching_since
            return None

        return check

    # ---------------------------------------------------------------- before the LLM call

    def prepare_step(self, nodes: Sequence[Node]) -> Dict[str, Any]:
        """Open one proposal, recovering first if needed. Returns {stop, reason, nodes}."""
        self._proposal_open = False
        if not self.execution_enabled:
            return self._stop("execution_disabled")
        snapshot = self.guard.snapshot()
        self._version = snapshot.version
        if not snapshot.running:
            return self._stop("permission_revoked")
        plan_id = getattr(self.guard, "plan_id", None)
        if self._plan_id is None:
            self._plan_id = plan_id
        elif plan_id != self._plan_id:
            # This task must not carry on under permissions granted for a different one.
            return self._stop("plan_changed")
        nodes = self._wait_ready(nodes)
        reason = self._problem(nodes)
        if not reason and self._failures >= self.failure_limit:
            # The app is right and the page is readable, so leaving it is the planner's decision.
            # Only the home screen has nothing to lose: there the target app may be opened.
            if not self._is_home(foreground_package(nodes)):
                if not self._replan_in_place():
                    return self._stop("consecutive_failures")
            else:
                reason = "consecutive_failures"
        if reason:
            nodes, stop_reason = self._recover(reason, nodes)
            if stop_reason:
                return self._stop(stop_reason)
        self._proposal_open = True
        self._planned_at = self._last_dump_at
        return {"stop": False, "reason": "", "nodes": nodes}

    def _replan_in_place(self) -> bool:
        """Give the planner one more streak on the same page. False if it already had one.

        The event's `recovered` stays None until the planner's next real progress makes it True,
        or another streak, recovery or stop makes it False.
        """
        self._close_replan(False)
        if "replan" in self._used_rungs:
            return False
        self._used_rungs.add("replan")
        self._failures = 0
        self._open_replan = {
            "event": "recovery", "reason": "consecutive_failures", "rung": "replan",
            "error": None, "recovered": None,
        }
        self.events.append(self._open_replan)
        return True

    def _close_replan(self, recovered: bool) -> None:
        if self._open_replan is not None:
            self._open_replan["recovered"] = recovered
            self._open_replan = None

    def _stop(self, reason: str) -> Dict[str, Any]:
        self._close_replan(False)
        self.events.append({"event": "stop", "reason": reason})
        return {"stop": True, "reason": reason, "nodes": []}

    def _recover(self, reason: str, nodes: List[Node]) -> Tuple[List[Node], str]:
        """`back` once, then relaunch once, then stop. Rungs reset only after real progress.

        Used for a wrong app, an unusable tree, or repeated failures on the home screen. An event's
        `recovered` means the run is back in an app it may work in; the home screen is usable but
        does not count.
        """
        self._close_replan(False)
        self._scroll_outward = False
        for rung in ("back", "relaunch"):
            pkg = foreground_package(nodes)
            if rung in self._used_rungs:
                continue
            if rung == "back" and (not pkg or self._is_home(pkg)):
                continue
            if rung == "relaunch" and not self.target_package:
                continue
            self._used_rungs.add(rung)
            before = page_signature(nodes)
            if rung == "back":
                error = a11y_runtime.execute_back(
                    nodes, expected_pkg=pkg, dump_fn=self._settled_dump, gate=self._gate("back"),
                )["error"]
            else:
                error = self._gate("open_app")()
                if not error:
                    try:
                        error = None if self._launch(self.target_package) else "launch_failed"
                    except Exception as exc:  # adb missing, timeout, non-zero exit
                        error = f"launch_failed:{type(exc).__name__}"
            if error in STOP_ERRORS:
                return nodes, error
            # The launcher may be allowed too, and it stays in front until the app has drawn.
            expected_pkg = self.target_package if rung == "relaunch" else ""
            nodes = self._wait_ready(self._read(), expected_pkg=expected_pkg)
            usable = not self._problem(nodes, expected_pkg) and (
                rung == "relaunch" and not error
                or reason != "consecutive_failures"
                or page_signature(nodes) != before
            )
            landed = foreground_package(nodes)
            self.events.append({
                "event": "recovery", "reason": reason, "rung": rung, "error": error,
                "recovered": usable and not self._is_home(landed), "landed_on_home": self._is_home(landed),
            })
            if usable:
                self._failures = 0
                return nodes, ""
        return nodes, reason

    def note_failure(self, reason: str) -> None:
        self._failures += 1

    # ---------------------------------------------------------------- after the LLM call

    def execute_action(
        self,
        action: Dict[str, Any],
        elements: Sequence[Any],
        pkg: str,
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        self._reset_timing()
        result = self._execute(action, elements, pkg, width, height)
        self._end_dispatch()
        # Age of the planner's tree at the first bridge call, or at the refusal if there was none.
        decided_at = self._first_dispatch_at or time.perf_counter()
        result["snapshot_age_ms"] = (
            None if self._planned_at is None else round((decided_at - self._planned_at) * 1000, 1)
        )
        result["stage_ms"] = {k: round(v * 1000, 1) for k, v in self._stage.items()}
        return result

    def _execute(self, action, elements, pkg, width, height) -> Dict[str, Any]:
        act = action.get("action")
        if not self.execution_enabled:
            return self._refuse(act, "execution_disabled")
        if not self._proposal_open:
            return self._refuse(act, "duplicate_action")
        self._proposal_open = False
        if act not in PLANNER_ACTIONS:
            return self._refuse(act, "unknown_action")

        t0 = time.perf_counter()
        fresh = self._read()
        self._stage["reread"] = time.perf_counter() - t0
        kind = classify_tree(fresh, pkg)
        if kind != "ready":
            return self._refuse(act, "package_mismatch" if kind == "wrong_app" else kind)
        if act == "back":
            if self._is_home(pkg):
                return self._refuse(act, "back_on_home", planner_state="unchanged")
            return self._finish(act, a11y_runtime.execute_back(
                fresh, expected_pkg=pkg, dump_fn=self._settled_dump, gate=self._gate("back"),
            ))
        if act == "swipe_up":
            outward = self._scroll_outward
            scrolled = a11y_runtime.execute_scroll(
                fresh, width, height, expected_pkg=pkg,
                dump_fn=self._settled_dump, gate=self._gate("scroll"), outward=outward,
            )
            result = self._finish(act, scrolled)
            # Progress has already cleared the flag. A lost reply or a refusal says nothing about
            # the container, so only a swipe that reached one and moved nothing sets it.
            if not scrolled["verified"]:
                self._scroll_outward = not outward and (
                    scrolled["performed"] is True or scrolled["error"] == "action_rejected")
            return result

        planned = elements[action["id"]].node
        if planned is None:
            return self._refuse(act, "stale_control")
        try:
            live = relocate(
                snapshot_identity(planned), fresh, expected_pkg=pkg,
                require_clickable=act == "click", require_editable=act == "type",
            )
        except RelocateError as exc:
            return self._refuse(act, exc.reason)
        if act == "type":
            return self._type(live, fresh, action["text"], pkg, width, height)
        return self._click(live, fresh, planned, pkg, width, height)

    def _type(self, live, fresh, text, pkg, width, height) -> Dict[str, Any]:
        kind = classify_input(live)
        if kind in HARD_BLOCKED_ACTIONS:
            return self._refuse(kind, "blocked_action")
        result = a11y_runtime.execute_input(
            live, fresh, text, width, height, expected_pkg=pkg,
            dump_fn=self._settled_dump, gate=self._gate("type"),
        )
        self._query, self._opened_card = text.strip() if result["verified"] else "", ()
        return self._finish("type", result)

    def _click(self, live, fresh, planned, pkg, width, height) -> Dict[str, Any]:
        kind = classify_click(live)
        if kind in HARD_BLOCKED_ACTIONS:
            return self._refuse(kind, "blocked_action")
        key = None
        if kind == "favorite":
            try:
                require_same_content(planned._tree, fresh, expected_pkg=pkg)
            except RelocateError as exc:
                return self._refuse(kind, exc.reason)
            # The toggle may still be settling, so a second tap could undo the first.
            if self._bookmark_unresolved and favorite_state(live) != "saved":
                return self._refuse(kind, "outcome_unknown")
        else:
            field = _search_ime_enter_field(live, fresh, pkg) if _is_editable_node(live) else None
            row = _suggestion_row(field, fresh, pkg) if field is not None else None
            if row is not None:
                # Tapping the matching suggestion submits the same query, and works in apps whose
                # custom field accepts ime_enter without acting on it.
                live, field = row, None
            key = (favorite_identity_key(live), tuple(live.labels()), page_signature(fresh))
            if key in self._uncertain:
                return self._refuse(kind, "outcome_unknown")
            if field is not None:
                enter_res = a11y_runtime.execute_ime_enter(
                    field, fresh, width, height, expected_pkg=pkg,
                    dump_fn=self._settled_dump, gate=self._gate("ime_enter"),
                )
                if enter_res["performed"] is None:
                    self._uncertain.add(key)
                return self._finish("ime_enter", enter_res)
        result = a11y_runtime.execute_click(
            live, fresh, width, height, expected_pkg=pkg, kind=kind,
            dump_fn=self._settled_dump, gate=self._gate(kind),
        )
        if kind == "favorite":
            if result["verified"]:
                self._bookmark_unresolved = False
                self._bookmarked = snapshot_content(fresh, pkg)
            elif result["performed"] is not False:
                self._bookmark_unresolved = True
        else:
            if result["performed"] is None:
                self._uncertain.add(key)
            # Any other tap keeps the card: it only counts on a page that shows its caption.
            has_caption = any(len(v) >= MIN_CAPTION_MATCH for v in live.labels())
            if result["performed"] is not False and has_caption and self._query and any(
                self._query == (n.attr.get(k) or "").strip()
                for n in fresh if n is not live for k in ("text", "content-desc")
            ):
                self._opened_card = tuple(live.labels())
        return self._finish(kind, result)

    def opened_item_text(self, goal: str, nodes: Sequence[Node]) -> str:
        """Full caption of the item on screen, as read from the result card this run opened.

        Empty unless this run typed the query quoted in the goal, tapped a card while that query was
        shown, and the page now shows the beginning of that card's caption.
        """
        if not self._opened_card or self._query not in _extract_quoted_terms(goal):
            return ""
        return _full_caption(self._opened_card, nodes)

    # ---------------------------------------------------------------- results

    def _refuse(self, kind: Any, error: str, planner_state: Optional[str] = None) -> Dict[str, Any]:
        result = self._finish(str(kind), a11y_runtime.empty_result(error=error))
        result["planner_state"] = planner_state
        return result

    def _finish(self, kind: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Translate an a11y_runtime result. `performed=None` never becomes success or failure."""
        performed, verified = result["performed"], bool(result["verified"])
        diff = result["state_diff"] or {}
        # A swipe that left the same content showing. Its side effects, such as the next photo of the
        # same post, are not progress. Another app or an unreadable page is not "the same content".
        unmoved = (
            kind == "swipe_up" and performed is True and not verified and diff.get("after_kind") == "ready"
            and diff.get("package_before") == diff.get("package_after"))
        changed = not unmoved and bool(PROGRESS_KINDS & set(diff.get("kinds") or ()))
        must_verify = kind in ("favorite", "type")
        if verified or (performed is True and not must_verify):
            outcome, error = "ok", ""
        elif performed is None:
            outcome, error = "unknown", "outcome_unknown"
        elif performed is True:
            outcome, error = "unknown", "verification_failed"
        else:
            outcome, error = "failed", result["error"] or "not_performed"

        if performed is not False and changed or verified:
            self._failures = 0
            self._used_rungs.clear()
            self._close_replan(True)
            self._scroll_outward = False
        elif error != "permission_revoked":  # the user spoke; the planner did nothing wrong
            self._failures += 1
        dispatched = {True: "yes", None: "maybe", False: "no"}[performed]
        cause = result["error"] or ""
        return {
            "ok": outcome == "ok",
            "error": error,
            "outcome": outcome,
            "dispatched": dispatched,
            "verified": verified,
            "kind": kind,
            "recovery": result["recovery"],
            "elapsed_ms": result["elapsed_ms"],
            "stop": error in STOP_ERRORS and not self._can_replan(kind, error),
            # A lost reply with a visible change is reported to the planner as a change.
            "planner_state": "unchanged" if unmoved else "changed" if performed is None and changed else None,
            # No labels or typed text here: this string goes to logs.
            "detail": f"{kind}:{outcome},dispatched={dispatched},verified={verified},err={error},cause={cause}",
        }

    def _can_replan(self, kind: str, error: str) -> bool:
        """The version changed during the step but the task still runs, e.g. a pause then resume."""
        return error == "permission_revoked" and kind != "favorite" and self.guard.snapshot().running

    def verify_done(self, ctx: Dict[str, Any]) -> Tuple[bool, str]:
        """Accept `done` only on evidence from a fresh tree, not the one the planner saw."""
        if not self.guard.snapshot().running:
            return False, "permission_revoked"
        fresh = self._read()
        problem = self._problem(fresh)
        if problem:
            return False, problem
        pkg = foreground_package(fresh)
        goal, claim = str(ctx.get("goal") or ""), str(ctx.get("result") or "")
        confirmed = (
            self._bookmarked is not None and any(favorite_state(n) == "saved" for n in fresh)
            and self._bookmarked.same_as(snapshot_content(fresh, pkg)))
        verifier = make_done_verifier(DonePolicy(require_saved=False, saved_item_confirmed=confirmed))
        evidence = {"goal": goal, "result": claim, "pkg": pkg, "elements": (), "raw_nodes": fresh}
        ok, reason = verifier(evidence)
        accepted = "ok"
        if not ok and reason.endswith("quoted_topic_absent"):
            item_text = self.opened_item_text(goal, fresh)
            if item_text:
                ok, reason = verifier({**evidence, "item_text": item_text})
                accepted = "ok:opened_card"  # the log shows that the page alone was not enough
        if not ok:
            return False, reason
        # The shared verifier accepts any one matching word, so check claimed numbers separately.
        screen = " ".join(v for n in fresh for v in (n.attr.get("text", ""), n.attr.get("content-desc", "")))
        numbers = [t for t in re.findall(r"\d[\d.]*\d", claim)]
        if any(not re.search(rf"(?<![\d.]){re.escape(t)}(?!\d)", screen) for t in numbers):
            return False, "missing_task_evidence:number_not_on_screen"
        if any(k in goal.lower() for k in _SAVE_GOAL_KEYWORDS):
            if self._bookmarked is None or not any(favorite_state(n) == "saved" for n in fresh):
                return False, "save_not_verified"
            if not self._bookmarked.same_as(snapshot_content(fresh, pkg)):
                return False, "content_changed"
        return True, accepted
