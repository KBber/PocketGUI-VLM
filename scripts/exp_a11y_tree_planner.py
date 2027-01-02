#!/usr/bin/env python3
"""Generic A11y numbered UI-tree multi-step planner frontend (B04-Planner).

Strictly ZERO app-specific hardcoding:
  - No app package whitelists, no app-specific resource IDs, no fixed label whitelists,
    and no hardcoded step scripts.
  - Navigation-first generic pruning within <=500 tokens: prioritizes top/bottom stable
    navigation bars and editable inputs (`edt`) over dense mid-screen scroll/chat lists.
  - Fine-grained dynamic GBNF grammar: physically restricts `click` to `clk` IDs and
    `type` to `edt` IDs (disabling `type` when no `edt` exists on screen).
  - Explicit history state-diff feedback (`changed` / `unchanged` / `error`) so the
    planner can detect stalls and recover via `back` or `swipe_up`.
  - Exports shared prompt/serialization/GBNF primitives reused 1-to-1 by
    `scripts/build_b04_planner_data.py` to guarantee zero train/serve format drift.
"""

import argparse
import base64
from dataclasses import dataclass, replace
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_bridge  # noqa: E402
from a11y_sanitize import safe_log_record, safe_xml, sanitize_log  # noqa: E402
from llm_client import DEFAULT_BASE_URL, chat, health  # noqa: E402
from ui_tree import Node, adb, foreground_package, parse, to_xml  # noqa: E402


PLANNER_SYSTEM_PROMPT_V1 = (
    "你是手机无障碍控件树多步规划助手。仅输出单步JSON动作："
    '{"action":"click","id":n} | {"action":"type","id":n,"text":"词"} | '
    '{"action":"swipe_up"} | {"action":"back"} | {"action":"done","result":"结果"}。'
    "规则：click仅选clk编号，type仅选edt编号(输入并回车)；"
    "若历史出现unchanged/error或误入无关/弹窗/直播页，用back或swipe_up脱困；"
    "目标达成或已见目标信息立即输出done。"
)

PLANNER_SYSTEM_PROMPT = (
    "你是手机无障碍控件树多步规划助手。仅输出单步JSON动作："
    '{"action":"click","id":n} | {"action":"type","id":n,"text":"词"} | '
    '{"action":"swipe_up"} | {"action":"back"} | {"action":"done","result":"结果"}。'
    "规则：click仅选clk编号，type仅选edt编号(仅输入文本，不自动回车，需另点搜索/提交)；"
    "若历史出现unchanged/error或误入无关/浏览器/弹窗/直播页，用back或swipe_up脱困；"
    "空树/错应用/未验证目标结果或未见已选中收藏态时严禁done，仅在确认达成后输出done。"
)

# Planner v3, about 62 tokens. Leaves most of a 350-400 token budget to the UI tree.
PLANNER_SYSTEM_PROMPT_COMPACT = (
    "输出单步JSON:click(clk)|type(edt,不回车)|swipe_up|back|done。"
    "错页/空树/失败用back或swipe_up;确认达成再done。"
)

# The only place prompts are chosen by name: data building, serving and evaluation all use it.
PROMPT_MODES: Dict[str, str] = {
    "v1": PLANNER_SYSTEM_PROMPT_V1,
    "v2": PLANNER_SYSTEM_PROMPT,
    "compact": PLANNER_SYSTEM_PROMPT_COMPACT,
}


def resolve_system_prompt(mode: str) -> str:
    if mode not in PROMPT_MODES:
        raise ValueError(f"Invalid prompt mode: {mode!r} (expected one of {', '.join(PROMPT_MODES)})")
    return PROMPT_MODES[mode]


def is_home_package(pkg: str) -> bool:
    """Launcher by package name. `back` does nothing there, so it is never sent or trained."""
    low = (pkg or "").lower()
    return "launcher" in low or low.endswith(".home")


# Bridge errors where blindly tapping stale bounding-box coordinates is unsafe
# (risk of clicking shifted ads/follow/comment/purchase buttons).
UNSAFE_TAP_FALLBACK_ERRORS = frozenset({
    "stale_control",
    "ambiguous_target",
    "target_missing",
    "node_not_clickable",
    "disabled_control",
})

# Planner v2 was trained on exactly three history error strings: `stale_control`,
# `ambiguous_target` and `done_rejected:em…`. This is the only place runtime errors are
# translated for the prompt; logs always keep the original error.
_LOOK_AGAIN, _PICK_ANOTHER = "stale_control", "ambiguous_target"
HISTORY_ERROR_V2: Dict[str, str] = {
    # The screen moved or could not be read: plan again from the new tree.
    "stale_control": _LOOK_AGAIN,
    "target_missing": _LOOK_AGAIN,
    "semantic_conflict": _LOOK_AGAIN,
    "package_mismatch": _LOOK_AGAIN,
    "mixed_window": _LOOK_AGAIN,
    "no_root": _LOOK_AGAIN,
    "empty_tree": _LOOK_AGAIN,
    "loading": _LOOK_AGAIN,
    "wrong_app": _LOOK_AGAIN,
    "content_changed": _LOOK_AGAIN,
    "outcome_unknown": _LOOK_AGAIN,
    "verification_failed": _LOOK_AGAIN,
    "not_performed": _LOOK_AGAIN,
    "action_rejected": _LOOK_AGAIN,
    "permission_revoked": _LOOK_AGAIN,
    # This control cannot be used: choose a different one.
    "ambiguous_target": _PICK_ANOTHER,
    "missing_identity": _PICK_ANOTHER,
    "unbound_target": _PICK_ANOTHER,
    "not_clickable": _PICK_ANOTHER,
    "not_enabled": _PICK_ANOTHER,
    "not_editable": _PICK_ANOTHER,
    "not_focusable": _PICK_ANOTHER,
    "focus_failed": _PICK_ANOTHER,
    "set_text_failed": _PICK_ANOTHER,
    "password_blocked": _PICK_ANOTHER,
    "favorite_unknown": _PICK_ANOTHER,
    "content_unknown": _PICK_ANOTHER,
    "blocked_action": _PICK_ANOTHER,
    "back_on_home": _PICK_ANOTHER,
}
HISTORY_VOCABS = ("v2", "v3")


def normalize_history_error(error: str, vocab: str = "v2") -> str:
    """Translate a runtime error into the planner's history vocabulary.

    `v2` returns only strings Planner v2 was trained on. `v3` keeps the canonical code and drops
    variable detail such as package names. An unlisted error reads as `stale_control` in v2 and
    `action_failed` in v3.
    """
    if vocab not in HISTORY_VOCABS:
        raise ValueError(f"Invalid history vocab: {vocab!r}")
    head, _, rest = str(error or "").partition(":")
    if head == "done_rejected":
        # v2 only ever saw the empty_tree reason (rendered `done_rejected:em…`).
        return "done_rejected:" + ("empty_tree" if vocab == "v2" else rest.partition(":")[0])
    if vocab == "v2":
        return HISTORY_ERROR_V2.get(head, _LOOK_AGAIN)
    return head if head in HISTORY_ERROR_V2 else "action_failed"


DoneVerifier = Callable[[Dict[str, Any]], Tuple[bool, str]]


@runtime_checkable
class C09ExecutionAdapter(Protocol):
    """Execution/verification interface for the C09 / a11y_runtime native bridge (maintained by anti).

    `runtime_adapter.A11yRuntimeAdapter` is the implementation. The loop also calls these
    optional hooks when present: `prepare_step(raw_nodes)` before each LLM call and
    `note_failure(reason)` after a parse error or rejected `done`. `execute_action` may also return
    `stop`, `planner_state`, `snapshot_age_ms` and `stage_ms`.
    """

    def dump_active_tree(self, *, retries: int = 3) -> Optional[str]:
        ...

    def execute_action(
        self,
        action: Dict[str, Any],
        elements: Sequence["IndexedElement"],
        pkg: str,
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        ...

    def verify_done(self, ctx: Dict[str, Any]) -> Tuple[bool, str]:
        ...


@dataclass(frozen=True)
class DonePolicy:
    """Generic completion-verification policy (zero app-specific hardcoding)."""

    expected_packages: Tuple[str, ...] = ()
    forbidden_packages: Tuple[str, ...] = ()
    require_saved: Optional[bool] = None  # None = auto-infer from goal text
    require_evidence_terms: Tuple[str, ...] = ()
    require_screen_grounding: bool = True
    # The caller checked that this run saved the item now on screen, so a bare "已收藏" is enough
    # when the goal names no topic either.
    saved_item_confirmed: bool = False
    reject_unrequested_launcher_or_browser: bool = True


_PLACEHOLDER_DONE_RESULTS = frozenset({
    "done",
    "ok",
    "okay",
    "success",
    "completed",
    "finished",
    "完成",
    "已完成",
    "好了",
    "成功",
    "已操作",
    "操作完成",
})

_SAVE_GOAL_KEYWORDS = ("收藏", "加入收藏", "书签", "bookmark", "favorite", "favourite", "save to")
_SAVED_STATE_POSITIVE_TEXT = (
    "已收藏",
    "取消收藏",
    "已选中",
    "已加入收藏",
    "saved",
    "bookmarked",
    "favorited",
    "favourited",
    "remove from",
    "unsave",
)
_SAVE_CONTROL_KEYWORDS = ("收藏", "bookmark", "favorite", "favourite", "save", "star")
_BROWSER_LAUNCHER_PKG_MARKERS = (
    "browser",
    "chrome",
    "miui.home",
    "launcher",
    "quicksearchbox",
)
_BROWSER_LAUNCHER_GOAL_KEYWORDS = (
    "浏览器",
    "网页",
    "桌面",
    "主屏幕",
    "主页",
    "browser",
    "chrome",
    "web",
    "home screen",
    "launcher",
)

_CLASS_SHORT = {
    "TextView": "Text",
    "ImageView": "Img",
    "ImageButton": "ImgBtn",
    "Button": "Btn",
    "EditText": "Input",
    "AutoCompleteTextView": "Input",
    "MultiAutoCompleteTextView": "Input",
    "LinearLayout": "Box",
    "RelativeLayout": "Box",
    "FrameLayout": "Box",
    "ViewGroup": "Box",
    "CheckBox": "Chk",
    "CheckedTextView": "Chk",
    "Switch": "Sw",
    "ToggleButton": "Sw",
    "RadioButton": "Radio",
    "SeekBar": "Bar",
    "ActionBar$Tab": "Tab",
    "TabWidget": "Tab",
}

_SCROLL_LIST_CLASSES = ("RecyclerView", "ListView", "GridView", "AbsListView")


@dataclass
class IndexedElement:
    idx: int
    node: Optional[Node]
    cls_short: str
    label: str
    primary_label: str
    flags: Tuple[str, ...]
    bounds: Tuple[int, int, int, int]
    clickable: bool
    editable: bool
    priority: int = 1
    pkg: str = ""

    @property
    def interactive(self) -> bool:
        return self.clickable or self.editable


def _clean_text(s: str, limit: int = 24) -> str:
    s = " ".join(str(s or "").split())
    return s[:limit] + ("…" if len(s) > limit else "")


# Longest label shown to the planner, including the "…" of a cut one.
LABEL_CAP = 18
# Bottom bars start below BOTTOM_AREA and reach past BOTTOM_NAV. Taller things are content.
BOTTOM_AREA = 0.78
BOTTOM_NAV = 0.88
_BUTTON_SUFFIX = re.compile(r"(?<=[^,，\s])[,，\s]*[,，]\s*按钮$")


def _join_labels(raw_labels: Sequence[str]) -> str:
    """First two labels without what TalkBack repeats: "经验，按钮" and "经验" give "经验"."""
    parts: List[str] = []
    for raw in raw_labels[:2]:
        part = _BUTTON_SUFFIX.sub("", raw.strip())
        if part and not any(part in kept for kept in parts):
            parts.append(part)
    return "/".join(parts)


# Controls whose top or centre is above this are top navigation.
TOP_NAV = 0.16
# A top tab strip with more tabs than this keeps only this many at navigation priority.
TAB_STRIP_KEEP = 3
_COUNTER = re.compile(r"\d+(?:\.\d+)?[万亿kKmM]?")


def _is_editable_node(n: Node) -> bool:
    cls = n.attr.get("class", "")
    return n.flag("enabled") and n.area > 0 and (
        n.flag("editable")
        or "EditText" in cls
        or "AutoCompleteTextView" in cls
    )


def _is_clickable_node(n: Node) -> bool:
    return n.flag("enabled") and n.area > 0 and (
        n.flag("clickable") or n.flag("checkable")
    )


def _is_interactive(n: Node) -> bool:
    return _is_clickable_node(n) or _is_editable_node(n)


def _has_interactive_ancestor(n: Node) -> bool:
    cur = n.parent
    while cur is not None:
        if _is_interactive(cur):
            return True
        cur = cur.parent
    return False


def _inside_scroll_list(n: Node) -> bool:
    cur = n.parent
    while cur is not None:
        cls = cur.attr.get("class", "").split(".")[-1]
        if cls in _SCROLL_LIST_CLASSES or (cur.flag("scrollable") and cls not in ("HorizontalScrollView",)):
            return True
        cur = cur.parent
    return False


def _inside_real_list(n: Node) -> bool:
    """True when ``n`` sits inside an actual list/grid container (not merely an outer ViewPager)."""
    cur = n.parent
    while cur is not None:
        cls = cur.attr.get("class", "").split(".")[-1]
        if cls in _SCROLL_LIST_CLASSES:
            return True
        cur = cur.parent
    return False


def _inside_list_card(n: Node, width: int, height: int) -> bool:
    """Part of a clickable list item, e.g. the author link of a result card.

    Navigation bar wrappers (top/bottom bar containers) and controls merely nested inside an
    outer ViewPager are not list cards and must keep their navigation priority.
    """
    cur = n.parent
    while cur is not None:
        if _is_clickable_node(cur) and not _is_overlay(cur.bounds, width, height):
            _, y1, _, y2 = cur.bounds
            cy = (y1 + y2) / 2.0
            is_top_bar = (y1 < height * TOP_NAV or cy < height * TOP_NAV) and y2 <= height * 0.30
            is_bot_bar = y1 >= height * BOTTOM_AREA and y2 > height * BOTTOM_NAV
            if is_top_bar or is_bot_bar:
                return False
            return _inside_real_list(cur)
        cur = cur.parent
    return False


def _is_overlay(bounds: Tuple[int, int, int, int], width: int, height: int) -> bool:
    x1, y1, x2, y2 = bounds
    return y2 - y1 > height * 0.6 and x2 - x1 > width * 0.8


def _is_sliver(bounds: Tuple[int, int, int, int], height: int) -> bool:
    """Too thin to be a real control: progress bars and dividers."""
    return bounds[3] - bounds[1] < max(16, int(height * 0.01))


def _full_label(n: Node) -> str:
    """Joined label before the length cap, for comparing two controls."""
    raw = n.labels() or [(n.attr.get("hint") or "").strip()]
    return " ".join(unicodedata.normalize("NFKC", _join_labels(raw)).split())


def _repeats_clickable_ancestor(n: Node, width: int, height: int) -> bool:
    """True if a clickable ancestor already offers this control under the same label or count.

    Only for an ancestor the planner will see. Anything that may do something else is kept: other
    labels, switches inside a row, and controls on top of a full-screen overlay.
    """
    label = _full_label(n)
    if not label:
        return False
    counter = re.compile(rf"(?<![\d.]){re.escape(label)}(?![\d.万亿kKmM])") if _COUNTER.fullmatch(label) else None
    cur = n.parent
    while cur is not None:
        cx, cy = cur.center
        if (
            _is_clickable_node(cur) and not _is_editable_node(cur)
            and 0 <= cx < width and 0 <= cy < height
            and not _is_overlay(cur.bounds, width, height)
            and (cur.flag("checkable") or not n.flag("checkable"))
        ):
            outer = _full_label(cur)
            if outer == label or (counter is not None and counter.search(outer)):
                return True
        cur = cur.parent
    return False


def _is_horizontal_strip(n: Node, width: int, height: int) -> bool:
    """A sideways-scrolling row: tabs, or filter chips in a thin RecyclerView."""
    if n.attr.get("class", "").endswith("HorizontalScrollView"):
        return True
    x1, y1, x2, y2 = n.bounds
    return n.flag("scrollable") and 0 < y2 - y1 < min(height * 0.15, width * 0.35, x2 - x1)


def _tab_strip(n: Optional[Node], width: int, height: int) -> Optional[Node]:
    """Nearest horizontal strip around ``n``."""
    cur = n.parent if n is not None else None
    while cur is not None and not _is_horizontal_strip(cur, width, height):
        cur = cur.parent
    return cur


def _is_filter_strip(strip: Optional[Node], height: int) -> bool:
    """A strip below the top bar. It refines the content, so it must not outrank the content.

    Judged by the strip's centre: its chips can start just above the top bar's limit.
    """
    return strip is not None and (strip.bounds[1] + strip.bounds[3]) / 2.0 >= height * TOP_NAV


def _demote_overflow_tabs(items: List[IndexedElement], width: int, height: int) -> List[IndexedElement]:
    """In each long top tab strip, only the selected tab and the first few others stay at p=0."""
    strips: Dict[int, List[IndexedElement]] = {}
    for el in items:
        strip = _tab_strip(el.node, width, height) if el.priority == 0 and not el.editable else None
        if strip is not None:
            strips.setdefault(id(strip), []).append(el)
    overflow = set()
    for tabs in strips.values():
        tabs.sort(key=lambda e: ("sel" not in e.flags, e.bounds[0]))
        overflow.update(id(el) for el in tabs[TAB_STRIP_KEEP:])
    return [replace(el, priority=2) if id(el) in overflow else el for el in items]


def _node_flags(n: Node, clickable: bool, editable: bool) -> Tuple[str, ...]:
    flags: List[str] = []
    if editable:
        flags.append("edt")
    if clickable:
        flags.append("clk")
    if n.flag("checkable"):
        flags.append("chkd" if n.flag("checked") else "chk")
    if n.flag("selected"):
        flags.append("sel")
    if n.flag("focused"):
        flags.append("foc")
    if n.flag("scrollable"):
        flags.append("scr")
    if not (clickable or editable):
        flags.append("txt")
    return tuple(flags)


def _compute_priority(
    bounds: Tuple[int, int, int, int],
    width: int,
    height: int,
    *,
    clickable: bool,
    editable: bool,
    in_scroll_list: bool,
    mid_list_rank: int,
    label_len: int,
    in_filter_strip: bool = False,
    in_list_card: bool = False,
) -> int:
    """Generic navigation-first priority (0=highest, 4=lowest). Zero app-specific rules.

    Every control outranks every passive text, so banners cannot push out app icons.
    """
    _, y1, _, y2 = bounds
    cy = (y1 + y2) / 2.0
    sliver = _is_sliver(bounds, height)
    in_top_nav = not sliver and (y1 < height * TOP_NAV or cy < height * TOP_NAV) and y2 <= height * 0.30
    in_bot_nav = not sliver and y1 >= height * BOTTOM_AREA and y2 > height * BOTTOM_NAV

    # Tier 0: editable inputs anywhere, plus top/bottom stable navigation bar controls
    if editable:
        return 0
    # (a card's own buttons are content, wherever the list has been scrolled to)
    if clickable and not in_list_card and (in_bot_nav or (in_top_nav and not in_filter_strip)):
        return 0

    # Tier 1: primary middle controls. Tier 2: the rest of a repetitive scroll/chat list,
    # filter strips, full-screen overlays and slivers (overflow tabs join them in _demote_overflow_tabs)
    if clickable:
        if in_filter_strip or sliver or _is_overlay(bounds, width, height):
            return 2
        return 2 if in_scroll_list and mid_list_rank >= 6 else 1

    # Tier 3: standalone readable text outside dense mid-screen scroll/chat lists
    if in_top_nav or in_bot_nav or (not in_scroll_list and label_len <= 32):
        return 3

    # Tier 4: dense scrolling list / chat / barrage text clutter
    return 4


def prune_ui_tree(
    nodes: Sequence[Node],
    width: int,
    height: int,
    max_nodes: int = 48,
) -> List[IndexedElement]:
    """Generic navigation-first UI tree pruner (coordinate-free in prompt, zero app hardcoding)."""
    raw_items: List[IndexedElement] = []
    seen = set()
    mid_scroll_counter = 0

    for n in nodes:
        if not n.flag("enabled") or n.area <= 0:
            continue
        cx, cy = n.center
        if not (0 <= cx < width and 0 <= cy < height):
            continue

        editable = _is_editable_node(n)
        clickable = _is_clickable_node(n)
        interactive = clickable or editable
        own_text = (n.attr.get("text") or "").strip()
        own_desc = (n.attr.get("content-desc") or "").strip()
        own_hint = (n.attr.get("hint") or "").strip()

        if interactive:
            if clickable and not editable and _repeats_clickable_ancestor(n, width, height):
                continue
            raw_labels = n.labels()
            if not raw_labels and own_hint:
                raw_labels = [own_hint]
            primary = raw_labels[0] if raw_labels else ""
            joined = _join_labels(raw_labels)
            if not joined and not editable:
                continue
            if not joined and editable:
                joined = "输入框"
        else:
            own = own_text or own_desc
            if not own or _has_interactive_ancestor(n):
                continue
            primary = own
            joined = _join_labels([own])

        label_clean = _clean_text(joined, limit=LABEL_CAP)
        if len(label_clean) > LABEL_CAP:
            label_clean = _clean_text(joined, limit=LABEL_CAP - 1)
        sig = (clickable, editable, label_clean, n.bounds)
        if sig in seen:
            continue
        seen.add(sig)

        in_scroll = _inside_scroll_list(n)
        in_filter_strip = _is_filter_strip(_tab_strip(n, width, height), height)
        in_list_card = in_scroll and _inside_list_card(n, width, height)
        in_mid = in_list_card or height * TOP_NAV <= cy <= height * BOTTOM_NAV
        # Filter chips, full-screen containers and slivers are not list items, so they use up no
        # place in the list.
        counted = interactive and in_scroll and in_mid and not in_filter_strip and not (
            _is_overlay(n.bounds, width, height) or _is_sliver(n.bounds, height))
        rank = mid_scroll_counter if counted else 0
        if counted:
            mid_scroll_counter += 1

        raw_cls = n.attr.get("class", "").split(".")[-1] or "View"
        cls_short = _CLASS_SHORT.get(raw_cls, raw_cls[:8])
        prio = _compute_priority(
            n.bounds,
            width,
            height,
            clickable=clickable,
            editable=editable,
            in_scroll_list=in_scroll,
            mid_list_rank=rank,
            label_len=len(label_clean),
            in_filter_strip=in_filter_strip,
            in_list_card=in_list_card,
        )
        raw_items.append(
            IndexedElement(
                idx=0,
                node=n,
                cls_short=cls_short,
                label=label_clean,
                primary_label=primary,
                flags=_node_flags(n, clickable, editable),
                bounds=n.bounds,
                clickable=clickable,
                editable=editable,
                priority=prio,
                pkg=n.attr.get("package", ""),
            )
        )

    raw_items = _demote_overflow_tabs(raw_items, width, height)
    # Keep up to max_nodes by navigation-first priority, then order spatially top-to-bottom
    raw_items.sort(key=lambda e: (e.priority, e.bounds[1], e.bounds[0]))
    selected = raw_items[:max_nodes]
    selected.sort(key=lambda e: (e.bounds[1], e.bounds[0], e.bounds[3], e.bounds[2]))

    out: List[IndexedElement] = []
    for i, el in enumerate(selected):
        out.append(replace(el, idx=i))
    return out


def format_element_line(el: IndexedElement) -> str:
    """Coordinate-free canonical line: `[id] 标签|类型|状态`."""
    return f"[{el.idx}] {el.label}|{el.cls_short}|{','.join(el.flags)}"


def format_history_entry(
    step: int,
    action: Dict[str, Any],
    state_diff: str,
    target_label: str = "",
    error: str = "",
    error_limit: Optional[int] = 16,
) -> str:
    """Canonical history line with explicit state diff (`changed` / `unchanged` / `error`).

    `error_limit=16` reproduces the truncated strings in the v2 training data byte for byte
    (`done_rejected:em…`). Use None for v3 data and serving so error codes stay whole.
    """
    if state_diff not in ("changed", "unchanged", "error"):
        raise ValueError(f"Invalid state_diff: {state_diff!r}")
    act = action.get("action", "?")
    if act == "click":
        lbl = _clean_text(target_label, limit=10)
        head = f"click({action.get('id')}:{lbl})" if lbl else f"click({action.get('id')})"
    elif act == "type":
        txt = _clean_text(str(action.get("text", "")), limit=12)
        head = f'type({action.get("id")},"{txt}")'
    elif act == "done":
        head = "done"
    else:
        head = str(act)
    if state_diff == "error" and error:
        shown = error if error_limit is None else _clean_text(error, limit=error_limit)
        return f"{step}:{head}->error({shown})"
    return f"{step}:{head}->{state_diff}"


def estimate_tokens(text: str) -> int:
    """Conservative token estimate calibrated on Qwen2.5 tokenizer for compact CN/ASCII UI trees."""
    return math.ceil(len(text) * 0.72)


def tree_signature(elements: Sequence[IndexedElement], pkg: str) -> str:
    payload = pkg + "|" + "|".join(f"{e.cls_short}:{e.label}:{e.bounds}" for e in elements[:40])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def select_budgeted_elements(
    elements: Sequence[IndexedElement],
    fixed_text_len: int,
    max_prompt_tokens: int = 500,
) -> List[IndexedElement]:
    """Select highest-priority elements fitting `max_prompt_tokens`, then re-index [0..K-1] spatially."""
    ranked = sorted(elements, key=lambda e: (e.priority, e.bounds[1], e.bounds[0]))
    chosen: List[IndexedElement] = []
    cur_len = fixed_text_len
    for el in ranked:
        # Reserve 2 chars for up to 2-digit re-indexed id
        approx_line = f"[99] {el.label}|{el.cls_short}|{','.join(el.flags)}"
        add_len = len(approx_line) + (1 if chosen else 0)
        if estimate_tokens("x" * (cur_len + add_len)) > max_prompt_tokens and chosen:
            continue
        chosen.append(el)
        cur_len += add_len

    chosen.sort(key=lambda e: (e.bounds[1], e.bounds[0], e.bounds[3], e.bounds[2]))
    return [replace(el, idx=i) for i, el in enumerate(chosen)]


# Newest history entries shown to the planner. v2 and v3 were trained with this many, and training
# rows or manifests without a `history_steps` field mean this value.
HISTORY_STEPS = 5

# (prompt tokens, history steps) used when neither is given. `compact` is set by the 93-screen
# budget matrix: 400/3 is the cheapest pair that keeps a result card on every results screen.
PROMPT_DEFAULTS: Dict[str, Tuple[int, int]] = {"compact": (400, 3)}
MAX_STEPS = 15


def resolve_prompt_limits(
    prompt_mode: str, max_prompt_tokens: Optional[int] = None, history_steps: Optional[int] = None,
) -> Tuple[int, int]:
    budget, steps = PROMPT_DEFAULTS.get(prompt_mode, (500, HISTORY_STEPS))
    return (
        budget if max_prompt_tokens is None else max_prompt_tokens,
        steps if history_steps is None else history_steps,
    )


_NO_CONTROLS = "(空)"


def render_user_prompt(goal: str, pkg: str, history: Sequence[str], elements: Sequence[IndexedElement]) -> str:
    """The user message for exactly these history entries and controls."""
    tree = "\n".join(format_element_line(el) for el in elements) if elements else _NO_CONTROLS
    return f"目标:{goal}\n包:{pkg or '?'}\n历史:{'; '.join(history) or '无'}\n控件:\n{tree}\n动作:"


def build_planner_prompt(
    goal: str,
    pkg: str,
    history: Sequence[str],
    elements: Sequence[IndexedElement],
    max_prompt_tokens: int = 500,
    *,
    system_prompt: str = PLANNER_SYSTEM_PROMPT,
    history_steps: int = HISTORY_STEPS,
) -> Tuple[str, List[IndexedElement]]:
    """Build coordinate-free user prompt strictly bounded within `max_prompt_tokens`.

    Prefix ordering keeps `system_prompt` + `目标:...` completely static across steps
    in a session so KV-cache prefix reuse (`cache_prompt=True`) can skip re-prefilling it.
    """
    if history_steps < 1:
        raise ValueError(f"history_steps must be at least 1, got {history_steps}")
    recent = history[-history_steps:]
    fixed_len = len(system_prompt) + len(render_user_prompt(goal, pkg, recent, ())) - len(_NO_CONTROLS) + 12
    kept_elems = select_budgeted_elements(elements, fixed_len, max_prompt_tokens=max_prompt_tokens)
    return render_user_prompt(goal, pkg, recent, kept_elems), kept_elems


def build_planner_messages(
    goal: str,
    pkg: str,
    history: Sequence[str],
    elements: Sequence[IndexedElement],
    max_prompt_tokens: int = 500,
    *,
    system_prompt: str = PLANNER_SYSTEM_PROMPT,
    history_steps: int = HISTORY_STEPS,
) -> Tuple[List[Dict[str, str]], List[IndexedElement]]:
    """Canonical `[system, user]` message list shared identically between live inference and B04 SFT."""
    user_prompt, kept_elems = build_planner_prompt(
        goal,
        pkg,
        history,
        elements,
        max_prompt_tokens=max_prompt_tokens,
        system_prompt=system_prompt,
        history_steps=history_steps,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return messages, kept_elems


def build_action_grammar(elements: Sequence[IndexedElement]) -> str:
    """Fine-grained GBNF locking `click` strictly to `clk` IDs and `type` strictly to `edt` IDs."""
    clk_ids = [el.idx for el in elements if el.clickable]
    edt_ids = [el.idx for el in elements if el.editable]

    root_choices: List[str] = []
    rules: List[str] = []

    if clk_ids:
        root_choices.append("click")
        clk_choices = " | ".join(f'"{i}"' for i in clk_ids)
        rules.append('click ::= "{\\"action\\":\\"click\\",\\"id\\":" clkid "}"')
        rules.append(f"clkid ::= {clk_choices}")

    if edt_ids:
        root_choices.append("type")
        edt_choices = " | ".join(f'"{i}"' for i in edt_ids)
        rules.append('type ::= "{\\"action\\":\\"type\\",\\"id\\":" edtid ",\\"text\\":" string "}"')
        rules.append(f"edtid ::= {edt_choices}")

    root_choices.extend(["swipe", "back", "done"])
    rules.extend([
        'swipe ::= "{\\"action\\":\\"swipe_up\\"}"',
        'back ::= "{\\"action\\":\\"back\\"}"',
        'done ::= "{\\"action\\":\\"done\\",\\"result\\":" string "}"',
        'string ::= "\\"" char* "\\""',
        'char ::= [^"\\\\\\x7f\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt])',
    ])
    return "\n".join([f"root ::= {' | '.join(root_choices)}", *rules])


def parse_action(
    raw: str,
    elements_or_count: Union[Sequence[IndexedElement], int],
) -> Dict[str, Any]:
    """Parse and validate single-step JSON action (including clk/edt type constraints)."""
    text = (raw or "").strip()
    format_status = "strict_json"
    obj = None
    try:
        obj = json.loads(text)
    except ValueError:
        m_brace = re.search(r"\{[^{}]*\}", text, re.S)
        if not m_brace:
            return {"ok": False, "format_status": "non_json", "error": "format_error:non_json", "action": None}
        format_status = "extra_text_around_json"
        try:
            obj = json.loads(m_brace.group(0))
        except ValueError:
            return {"ok": False, "format_status": format_status, "error": "format_error:invalid_json", "action": None}

    if not isinstance(obj, dict):
        return {"ok": False, "format_status": format_status, "error": "format_error:not_object", "action": None}

    act = obj.get("action")
    if act not in ("click", "type", "swipe_up", "back", "done"):
        return {"ok": False, "format_status": format_status, "error": f"format_error:unknown_action({act!r})", "action": obj}

    elements: Optional[Sequence[IndexedElement]] = (
        None if isinstance(elements_or_count, int) else elements_or_count
    )
    num_elements = elements_or_count if isinstance(elements_or_count, int) else len(elements_or_count)

    if act in ("click", "type"):
        cid = obj.get("id")
        if type(cid) is not int:
            return {"ok": False, "format_status": format_status, "error": f"format_error:invalid_id_type({cid!r})", "action": obj}
        if not (0 <= cid < num_elements):
            return {"ok": False, "format_status": format_status, "error": f"wrong_id:out_of_range({cid},n={num_elements})", "action": obj}
        if elements is not None:
            el = elements[cid]
            if act == "click" and not el.clickable:
                return {"ok": False, "format_status": format_status, "error": f"wrong_id:not_clickable({cid})", "action": obj}
            if act == "type" and not el.editable:
                return {"ok": False, "format_status": format_status, "error": f"wrong_id:not_editable({cid})", "action": obj}
        if act == "type":
            val = obj.get("text")
            if not isinstance(val, str) or not val.strip():
                return {"ok": False, "format_status": format_status, "error": "format_error:missing_type_text", "action": obj}

    return {"ok": True, "format_status": format_status, "error": None, "action": obj}


def _find_adb_keyboard_ime() -> Optional[str]:
    try:
        out = adb("shell", "ime", "list", "-a", "-s", timeout=8).decode("utf-8", "replace")
        for line in out.splitlines():
            s = line.strip()
            if "adbkeyboard" in s.lower():
                return s
    except Exception:
        pass
    return None


def _input_text_generic(text: str, submit_enter: bool = False) -> Tuple[bool, str]:
    """Generic text injection via ADBKeyBoard (Unicode) or ASCII input.

    Input and submission are decoupled by default (`submit_enter=False`) so typing
    into global/app search boxes never triggers accidental Enter navigation.
    """
    q = text.strip()
    if not q:
        return False, "empty_text"
    adb_ime = _find_adb_keyboard_ime()
    if adb_ime:
        orig_ime = ""
        try:
            orig_ime = adb("shell", "settings", "get", "secure", "default_input_method", timeout=5).decode("utf-8", "replace").strip()
        except Exception:
            pass
        switched = False
        try:
            if orig_ime != adb_ime:
                adb("shell", "ime", "enable", adb_ime, timeout=8)
                adb("shell", "ime", "set", adb_ime, timeout=8)
                switched = True
                time.sleep(0.4)
            b64 = base64.b64encode(q.encode("utf-8")).decode("ascii")
            adb("shell", "am", "broadcast", "-a", "ADB_CLEAR_TEXT", timeout=8)
            time.sleep(0.15)
            adb("shell", "am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", b64, timeout=8)
            time.sleep(0.3)
        finally:
            if switched and orig_ime and orig_ime != "null":
                try:
                    adb("shell", "ime", "set", orig_ime, timeout=8)
                except Exception:
                    pass
        if submit_enter:
            adb("shell", "input", "keyevent", "66", timeout=8)
        return True, "adb_keyboard_b64+enter" if submit_enter else "adb_keyboard_b64"
    if q.isascii():
        adb("shell", "input", "text", q.replace(" ", "%s"), timeout=8)
        if submit_enter:
            adb("shell", "input", "keyevent", "66", timeout=8)
        return True, "ascii+enter" if submit_enter else "ascii"
    return False, "chinese_input_requires_adbkeyboard"


def _bounds_center(bounds: Tuple[int, int, int, int]) -> Optional[Tuple[int, int]]:
    x1, y1, x2, y2 = bounds
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 + x2) // 2, (y1 + y2) // 2


_GROUNDING_STOP_CJK = frozenset({
    "打开", "进入", "点击", "查看", "完成", "任务", "应用", "软件", "页面", "已经", "确认",
    "收藏", "已收", "取消", "视频", "笔记", "帖子", "图文", "内容", "相关", "搜索", "结果",
    "成功", "信息", "按钮", "推荐", "首页", "结束", "点进", "第一", "一条",
})
_GROUNDING_STOP_ASCII = frozenset({
    "done", "ok", "saved", "bookmarked", "favorited", "favourited",
    "video", "post", "note", "search", "open", "click", "view", "page", "app", "button",
})
_QUOTED_TERM_RE = re.compile(r'[“"「『]([^”"」』]{2,40})[”"」』]')


# An app or page to open, not the topic: it need not be on the last screen.
_OPENS_QUOTED_RE = re.compile(r"(?:打开|启动|进入|open|launch)\s*(?:the\s+)?$", re.IGNORECASE)
_GENERIC_CLAIM_RE = re.compile(
    r"已经|已|请|把|将|帮我|成功|完成|收藏|保存|取消|这条|这个|这篇|该条|当前|本条|第一条|第一个|视频|笔记|帖子|图文|内容|文章|并|后|了|结束|[\W_]+")


def _names_no_topic(text: str) -> bool:
    """`收藏这条视频` or `已收藏`: nothing in it can be looked up on the screen."""
    return not _GENERIC_CLAIM_RE.sub("", text)


def _topic_on_screen(term: str, screen_blob: str) -> bool:
    """The whole phrase, or at least half of its pieces. One shared word such as 模型 is not enough."""
    if term.lower() in screen_blob:
        return True
    pieces = set(_extract_grounding_tokens(term))
    return bool(pieces) and 2 * sum(p in screen_blob for p in pieces) >= len(pieces)


def _is_query_echo(text: str, terms: Sequence[str]) -> bool:
    """A search bar or chip that only repeats the query, e.g. `端侧大模型` or `搜索：端侧大模型`.

    It shows what was searched, not what the item is about. `#端侧大模型` is a tag and does count.
    """
    gap = r"[\s:：,，、/\"'“”]*"
    return any(re.fullmatch(
        rf"(?:相关)?(?:搜索|搜一搜|搜|search)?{gap}{re.escape(t)}{gap}(?:搜索|search)?{gap}(?:按钮)?", text.strip(), re.IGNORECASE)
        for t in terms)


def _extract_quoted_terms(text: str) -> List[str]:
    """Extract explicit quoted topic/query phrases from a goal (e.g. ``搜索“端侧大模型”``)."""
    terms: List[str] = []
    for m in _QUOTED_TERM_RE.finditer(str(text or "")):
        val = " ".join(m.group(1).split()).strip()
        if val and val not in terms and not _OPENS_QUOTED_RE.search(text[:m.start()]):
            terms.append(val)
    return terms


def _extract_grounding_tokens(text: str) -> List[str]:
    """Extract meaningful >=2-char ASCII words and CJK bigrams for generic screen grounding."""
    raw = str(text or "").lower()
    tokens: List[str] = []
    for tok in re.findall(r"[a-z0-9_.-]{2,}", raw):
        if tok not in _GROUNDING_STOP_ASCII:
            tokens.append(tok)
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", raw):
        if run in _GROUNDING_STOP_CJK:
            continue
        if len(run) <= 4:
            tokens.append(run)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _GROUNDING_STOP_CJK:
                tokens.append(bg)
    return tokens


def _collect_screen_text(elements: Sequence[IndexedElement], raw_nodes: Sequence[Node]) -> str:
    parts: List[str] = []
    for el in elements:
        if el.label:
            parts.append(el.label)
        if el.primary_label and el.primary_label != el.label:
            parts.append(el.primary_label)
    for n in raw_nodes:
        t = (n.attr.get("text") or "").strip()
        d = (n.attr.get("content-desc") or "").strip()
        if t:
            parts.append(t)
        if d:
            parts.append(d)
    return " ".join(parts).lower()


def _has_verified_saved_state(elements: Sequence[IndexedElement], raw_nodes: Sequence[Node]) -> bool:
    for el in elements:
        lbl = f"{el.label} {el.primary_label}".lower()
        if any(k in lbl for k in _SAVED_STATE_POSITIVE_TEXT):
            return True
        if any(k in lbl for k in _SAVE_CONTROL_KEYWORDS) and ("sel" in el.flags or "chkd" in el.flags):
            return True
    for n in raw_nodes:
        lbl = f"{n.attr.get('text', '')} {n.attr.get('content-desc', '')}".lower()
        if any(k in lbl for k in _SAVED_STATE_POSITIVE_TEXT):
            return True
        if any(k in lbl for k in _SAVE_CONTROL_KEYWORDS) and (n.flag("selected") or n.flag("checked")):
            return True
    return False


def make_done_verifier(policy: Optional[DonePolicy] = None) -> DoneVerifier:
    """Create a generic `done` verifier enforcing app, evidence, and saved-state boundaries."""
    pol = policy or DonePolicy()

    def _verify(ctx: Dict[str, Any]) -> Tuple[bool, str]:
        elements = ctx.get("elements") or ()
        raw_nodes = ctx.get("raw_nodes") or ()
        pkg = str(ctx.get("pkg") or "").strip()
        goal = str(ctx.get("goal") or "").strip()
        result_text = str(ctx.get("result") or "").strip()

        if not elements and not raw_nodes:
            return False, "empty_tree"
        if not result_text:
            return False, "empty_result"
        if result_text.lower() in _PLACEHOLDER_DONE_RESULTS:
            return False, "missing_task_evidence:placeholder_result"

        if pol.expected_packages and pkg not in pol.expected_packages:
            return False, f"wrong_app:{pkg or 'unknown'}"
        if pol.forbidden_packages and pkg in pol.forbidden_packages:
            return False, f"wrong_app:{pkg}"

        if pol.reject_unrequested_launcher_or_browser and pkg:
            pkg_low = pkg.lower()
            goal_low = goal.lower()
            if any(m in pkg_low for m in _BROWSER_LAUNCHER_PKG_MARKERS) and not any(
                k in goal_low for k in _BROWSER_LAUNCHER_GOAL_KEYWORDS
            ):
                return False, f"wrong_app:{pkg}"

        need_saved = (
            pol.require_saved
            if pol.require_saved is not None
            else any(k in goal.lower() for k in _SAVE_GOAL_KEYWORDS)
        )
        if need_saved and not _has_verified_saved_state(elements, raw_nodes):
            return False, "save_not_verified"

        screen_blob = _collect_screen_text(elements, raw_nodes)
        if pol.require_evidence_terms:
            if not any(term.lower() in screen_blob for term in pol.require_evidence_terms if term.strip()):
                return False, "missing_task_evidence:required_term_absent"

        if pol.require_screen_grounding:
            if not screen_blob.strip():
                return False, "missing_task_evidence:blank_screen"
            quoted_terms = _extract_quoted_terms(goal)
            save_goal = any(k in goal.lower() for k in _SAVE_GOAL_KEYWORDS)
            # The item that was saved must show the topic. The query left in a search box or repeated
            # in a search bar proves nothing. A caption cut short on the page may be read in full from
            # the result card that opened it: `item_text`, see C09ExecutionAdapter.opened_item_text.
            topic_blob = " ".join(
                t for t in (
                    *(v for e in elements if not e.editable for v in (e.label, e.primary_label)),
                    *(n.attr.get(k) or "" for n in raw_nodes for k in ("text", "content-desc")
                      if not n.flag("editable") and not n.attr.get("class", "").endswith("EditText")),
                ) if t and not _is_query_echo(t, quoted_terms)
            ).lower() if save_goal else screen_blob
            item_text = str(ctx.get("item_text") or "").lower() if save_goal else ""
            if not all(_topic_on_screen(term, topic_blob) or _topic_on_screen(term, item_text) for term in quoted_terms):
                return False, "missing_task_evidence:quoted_topic_absent"
            if pol.saved_item_confirmed and save_goal and _names_no_topic(goal) and _names_no_topic(result_text):
                return True, "ok"
            # `已收藏` names nothing to look up. The topic was checked above, so the goal stands in for it.
            bare = save_goal and bool(quoted_terms) and _names_no_topic(result_text)
            res_tokens = [] if bare else _extract_grounding_tokens(result_text)
            goal_tokens = _extract_grounding_tokens(goal)
            check_tokens = res_tokens or goal_tokens
            if check_tokens and not any(tok in screen_blob for tok in check_tokens):
                return False, "missing_task_evidence:ungrounded_result"
            if not res_tokens and not quoted_terms:
                return False, "missing_task_evidence:generic_result"

        return True, "ok"

    return _verify


default_done_verifier: DoneVerifier = make_done_verifier(DonePolicy())


def execute_action(
    action: Dict[str, Any],
    elements: Sequence[IndexedElement],
    pkg: str,
    width: int = 1080,
    height: int = 2400,
    *,
    allow_safe_tap_fallback: bool = False,
) -> Dict[str, Any]:
    """Execute one parsed action via generic `a11y_bridge`.

    Safety invariants (B04-v2):
      - `stale_control` / `ambiguous_target` (and other unsafe bridge errors) NEVER fall
        back to blind stale-coordinate `adb input tap`; caller must re-dump fresh UI tree.
      - `type` strictly separates text input from submission (`submit_enter=False`) so
        search/app boxes do not accidentally launch browsers via Enter.
      - Safe global navigation gestures (`swipe_up` center scroll, `back` keyevent 4)
        retain generic ADB fallback when `a11y_bridge` reports multi-scroller ambiguity.
    """
    act = action["action"]
    if act == "done":
        return {"ok": True, "detail": f"done({action.get('result', '')})", "error": "", "result": action.get("result", "")}

    if act == "back":
        res = a11y_bridge.back(package=pkg or None, readback=False)
        ok = bool(res.get("ok") and res.get("performed"))
        if ok:
            return {
                "ok": True,
                "error": "",
                "detail": f"back:ok={res.get('ok')},chg={res.get('changed')},err={res.get('error')}",
                "bridge": res,
            }
        adb("shell", "input", "keyevent", "4", timeout=8)
        return {
            "ok": True,
            "error": "",
            "detail": f"back:bridge_err={res.get('error')},fallback=adb_keyevent_4",
            "bridge": res,
        }

    if act == "swipe_up":
        res = a11y_bridge.scroll(pkg, "forward", readback=False)
        ok = bool(res.get("ok") and res.get("performed"))
        if ok:
            return {
                "ok": True,
                "error": "",
                "detail": f"swipe_up:ok={res.get('ok')},chg={res.get('changed')},err={res.get('error')}",
                "bridge": res,
            }
        cx = max(1, int(width * 0.5))
        y_from = max(1, int(height * 0.78))
        y_to = max(1, int(height * 0.24))
        adb("shell", "input", "swipe", str(cx), str(y_from), str(cx), str(y_to), "320", timeout=10)
        return {
            "ok": True,
            "error": "",
            "detail": f"swipe_up:bridge_err={res.get('error')},fallback=adb_swipe({cx},{y_from}->{y_to})",
            "bridge": res,
        }

    el = elements[action["id"]]
    target_pkg = el.pkg or (el.node.attr.get("package") if el.node else "") or pkg
    if act == "click":
        res = a11y_bridge.click(target_pkg, el.primary_label, el.bounds, readback=False)
        ok = bool(res.get("ok") and res.get("performed"))
        if ok:
            return {
                "ok": True,
                "error": "",
                "detail": f"click[{el.idx} '{el.label[:16]}']:ok={res.get('ok')},chg={res.get('changed')},err={res.get('error')}",
                "bridge": res,
            }
        err = str(res.get("error") or "not_performed")
        if err in UNSAFE_TAP_FALLBACK_ERRORS or not allow_safe_tap_fallback:
            return {
                "ok": False,
                "error": err,
                "detail": f"click[{el.idx} '{el.label[:16]}']:ok=False,err={err},no_stale_tap",
                "bridge": res,
            }
        center = _bounds_center(el.bounds)
        if center is not None:
            adb("shell", "input", "tap", str(center[0]), str(center[1]), timeout=8)
            return {
                "ok": True,
                "error": "",
                "detail": f"click[{el.idx} '{el.label[:16]}']:bridge_err={err},fallback=adb_tap({center[0]},{center[1]})",
                "bridge": res,
            }
        return {
            "ok": False,
            "error": err,
            "detail": f"click[{el.idx} '{el.label[:16]}']:ok={res.get('ok')},chg={res.get('changed')},err={err}",
            "bridge": res,
        }

    if act == "type":
        res = a11y_bridge.click(target_pkg, el.primary_label, el.bounds, readback=False)
        foc_ok = bool(res.get("ok") and res.get("performed"))
        foc_err = "" if foc_ok else str(res.get("error") or "not_performed")
        foc_mode = "bridge"
        if not foc_ok:
            if foc_err in UNSAFE_TAP_FALLBACK_ERRORS or not allow_safe_tap_fallback:
                return {
                    "ok": False,
                    "error": foc_err,
                    "detail": f"type[{el.idx} '{action['text']}']:foc=False,err={foc_err},no_stale_tap",
                    "bridge": res,
                }
            center = _bounds_center(el.bounds)
            if center is not None:
                adb("shell", "input", "tap", str(center[0]), str(center[1]), timeout=8)
                foc_ok = True
                foc_mode = f"adb_tap({center[0]},{center[1]})"
        if not foc_ok:
            return {
                "ok": False,
                "error": foc_err or "focus_failed",
                "detail": f"type[{el.idx} '{action['text']}']:foc=False,err={foc_err}",
                "bridge": res,
            }
        time.sleep(0.4)
        ok_in, mode = _input_text_generic(action["text"], submit_enter=False)
        err = "" if ok_in else mode
        return {
            "ok": bool(ok_in),
            "error": err,
            "detail": f"type[{el.idx} '{action['text']}']:foc={foc_ok}({foc_mode}),in={ok_in}({mode})",
            "bridge": res,
        }

    return {"ok": False, "error": f"unsupported:{act}", "detail": f"unsupported_action:{act}"}


def new_run_id() -> str:
    """Readable id. Digit runs stay short so it can never look like a phone or ID number."""
    return f"run-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


def _read_telemetry(telemetry_fn: Optional[Callable[[], Dict[str, Any]]]) -> Dict[str, Any]:
    """Numeric readings only. A failing sensor must not end a run."""
    if telemetry_fn is None:
        return {}
    try:
        return {
            str(k): v for k, v in dict(telemetry_fn() or {}).items()
            if v is None or type(v) in (int, float)
        }
    except Exception as exc:
        return {"error": type(exc).__name__}


def describe_frame(
    goal: str,
    pkg: str,
    history: Sequence[str],
    pruned_all: Sequence[IndexedElement],
    kept: Sequence[IndexedElement],
    raw_nodes: Sequence[Node],
    screen_size: Tuple[int, int],
) -> Dict[str, Any]:
    """Everything needed to show this step to another model, sanitized.

    `elements` lists every candidate before the token budget. `id` is the number the planner saw,
    or None if the budget dropped the element. A label is redacted whenever the sanitizer changed
    its part of the tree, which includes all text typed into fields, so it never shows more than
    `raw_xml`. If the tree cannot be cleaned, only the reasons are kept.
    """
    xml, issues = safe_xml(to_xml(raw_nodes))
    clean = parse(xml or "")
    if issues or len(clean) != len(raw_nodes):
        return {"withheld": issues or ["tree_mismatch"]}
    redacted = {id(n) for n, c in zip(raw_nodes, clean) if n.attr != c.attr}

    def label(el: IndexedElement) -> str:
        stack = [el.node]
        while stack:
            n = stack.pop()
            if id(n) in redacted:
                return "[redacted]"
            stack.extend(n.children)
        return el.label

    ids = {id(el.node): el.idx for el in kept}
    frame = safe_log_record({
        "goal": goal,
        "pkg": pkg,
        "screen_size": list(screen_size),
        "history": list(history),
        "elements": [
            {
                "id": ids.get(id(el.node)), "priority": el.priority, "type": el.cls_short,
                "label": label(el), "flags": ",".join(el.flags), "bounds": list(el.bounds),
            }
            for el in pruned_all
        ],
    })
    return {"withheld": frame["log_withheld"]} if "log_withheld" in frame else {**frame, "raw_xml": xml}


def run_task_loop(
    goal: str,
    *,
    base_url: str,
    max_steps: int = MAX_STEPS,
    max_nodes: int = 48,
    max_prompt_tokens: Optional[int] = None,
    use_grammar: bool = True,
    cache_prompt: bool = False,
    width: int = 1080,
    height: int = 2400,
    max_tokens: int = 64,
    timeout: float = 60.0,
    settle_s: float = 1.6,
    done_verifier: Optional[DoneVerifier] = default_done_verifier,
    c09_adapter: Optional[C09ExecutionAdapter] = None,
    history_vocab: str = "v2",
    prompt_mode: str = "v2",
    history_steps: Optional[int] = None,
    run_id: str = "",
    task: str = "",
    config: str = "",
    step_log_path: Optional[Path] = None,
    telemetry_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    log_frames: bool = True,
) -> Dict[str, Any]:
    """Run generic A11y numbered tree planner for up to `max_steps` steps.

    If `c09_adapter` (C09 / a11y_runtime native execution/verification interface maintained by anti) is supplied,
    tree dumping, action execution, and `done` readback verification delegate to it.
    `history_vocab`, `prompt_mode`, `history_steps` and `max_prompt_tokens` must match the planner's
    training data.
    `history_vocab` applies only with an adapter. Unset limits come from `resolve_prompt_limits`.

    `run_id`, `task` and `config` label every step record. `step_log_path` appends each record as
    one JSON line as soon as the step ends. `telemetry_fn` is read once per step.
    `log_frames` adds the whole screen to each record (see `describe_frame`) and the last screen to
    the report. All logged output is sanitized; the prompt sent to the model is not.
    """
    max_prompt_tokens, history_steps = resolve_prompt_limits(prompt_mode, max_prompt_tokens, history_steps)
    if history_vocab not in HISTORY_VOCABS:
        raise ValueError(f"Invalid history vocab: {history_vocab!r}")
    if history_steps < 1:
        raise ValueError(f"history_steps must be at least 1, got {history_steps}")
    system_prompt = resolve_system_prompt(prompt_mode)
    prepare_step = getattr(c09_adapter, "prepare_step", None)
    note_failure = getattr(c09_adapter, "note_failure", None) or (lambda reason: None)
    backend = "c09_adapter" if c09_adapter is not None else "a11y_bridge"
    run_id = run_id or new_run_id()
    task = task or goal
    config = config or (
        f"{backend},history={history_vocab},cache={'on' if cache_prompt else 'off'},"
        f"prompt={max_prompt_tokens},grammar={'on' if use_grammar else 'off'}"
        + ("" if prompt_mode == "v2" else f",mode={prompt_mode}")
        + ("" if history_steps == HISTORY_STEPS else f",steps={history_steps}")
    )
    error_limit = None if c09_adapter is not None and history_vocab == "v3" else 16

    def _history_error(error: str) -> str:
        return error if c09_adapter is None else normalize_history_error(error, history_vocab)

    t_start = time.perf_counter()
    history: List[str] = []
    steps_log: List[Dict[str, Any]] = []
    seen_state_actions: Dict[Tuple[str, str], int] = {}
    status = "max_steps_exceeded"
    final_result = ""
    last_nodes: List[Node] = []

    def _dump_xml(retries: int) -> Optional[str]:
        if c09_adapter is not None:
            return c09_adapter.dump_active_tree(retries=retries)
        return a11y_bridge.dump_xml(retries=retries, windows="active", fresh=True)

    def _since(t0: float) -> float:
        return round((time.perf_counter() - t0) * 1000.0, 1)

    for step in range(1, max_steps + 1):
        raw_nodes: List[Node] = []
        stage_ms: Dict[str, Optional[float]] = {
            "snapshot": None, "prepare": None, "prefill": None, "decode": None, "reread": None,
            "dispatch": None, "settle": None, "telemetry": None, "sanitize": None,
        }
        snapshot_age_ms: Optional[float] = None
        t_snapshot = snapshot_at = time.perf_counter()
        for _attempt in range(3):
            snapshot_at = time.perf_counter()
            xml = _dump_xml(retries=3)
            raw_nodes = parse(xml or "")
            if raw_nodes:
                break
            time.sleep(1.5)
        stage_ms["snapshot"] = _since(t_snapshot)
        if prepare_step is not None:
            t_prepare = time.perf_counter()
            # Permission check and rule-based recovery run here, before paying for an LLM call.
            prepared = prepare_step(raw_nodes)
            if prepared["stop"]:
                status = f"stopped:{prepared['reason']}"
                break
            raw_nodes = prepared["nodes"]
            stage_ms["prepare"] = _since(t_prepare)
        pkg = foreground_package(raw_nodes) or ""
        pruned_all = prune_ui_tree(raw_nodes, width, height, max_nodes=max_nodes)
        messages, elements = build_planner_messages(
            goal, pkg, history, pruned_all, max_prompt_tokens=max_prompt_tokens, system_prompt=system_prompt,
            history_steps=history_steps,
        )
        sig_before = tree_signature(pruned_all, pkg)
        last_nodes, after_pkg, history_before = raw_nodes, pkg, list(history)
        full_text = messages[0]["content"] + "\n" + messages[1]["content"]
        est_tok = estimate_tokens(full_text)
        grammar = build_action_grammar(elements) if use_grammar else None

        t0 = time.perf_counter()
        raw_out = ""
        timings: Dict[str, Any] = {}
        llm_err: Optional[str] = None
        try:
            raw_out, timings, _ = chat(
                messages=messages,
                grammar=grammar,
                max_tokens=max_tokens,
                temperature=0.0,
                cache_prompt=cache_prompt,
                base_url=base_url,
                timeout=timeout,
            )
        except Exception as exc:
            llm_err = f"{type(exc).__name__}:{exc}"
        wall_ms = _since(t0)
        for stage, key in (("prefill", "prompt_ms"), ("decode", "predicted_ms")):
            if isinstance(timings.get(key), (int, float)):
                stage_ms[stage] = round(float(timings[key]), 1)

        parsed = (
            {"ok": False, "format_status": "llm_error", "error": llm_err, "action": None}
            if llm_err
            else parse_action(raw_out, elements)
        )

        exec_res: Dict[str, Any] = {"ok": False, "error": "not_executed", "detail": "not_executed"}
        root_cause = "ok"
        state_diff = "error"
        sig_after = sig_before
        done_verified: Optional[bool] = None

        if not parsed["ok"]:
            root_cause = str(parsed["error"])
            history.append(f"{step}:parse->error({_clean_text(root_cause, 16)})")
            note_failure(root_cause)
        else:
            act = parsed["action"]
            act_key = json.dumps(act, ensure_ascii=False, sort_keys=True)
            repeat_cnt = seen_state_actions.get((sig_before, act_key), 0) + 1
            seen_state_actions[(sig_before, act_key)] = repeat_cnt
            snapshot_age_ms = _since(snapshot_at)

            target_label = elements[act["id"]].label if act["action"] in ("click", "type") else ""
            if act["action"] == "done":
                done_ctx = {
                    "goal": goal,
                    "result": str(act.get("result", "")),
                    "pkg": pkg,
                    "elements": elements,
                    "raw_nodes": raw_nodes,
                    "history": list(history),
                    "step": step,
                }
                opened_item_text = getattr(c09_adapter, "opened_item_text", None)
                if opened_item_text is not None:
                    done_ctx["item_text"] = opened_item_text(goal, raw_nodes)
                if done_verifier is not None:
                    verified_ok, verify_reason = done_verifier(done_ctx)
                else:
                    verified_ok, verify_reason = True, "verifier_disabled"
                if verified_ok and c09_adapter is not None and hasattr(c09_adapter, "verify_done"):
                    verified_ok, verify_reason = c09_adapter.verify_done(done_ctx)
                done_verified = bool(verified_ok)
                if verified_ok:
                    exec_res = {"ok": True, "error": "", "detail": f"done({act.get('result', '')}):verified={verify_reason}"}
                    status = "done"
                    final_result = str(act.get("result", ""))
                    state_diff = "changed"
                    history.append(format_history_entry(step, act, "changed"))
                else:
                    err_tag = f"done_rejected:{verify_reason}"
                    exec_res = {"ok": False, "error": err_tag, "detail": f"done_rejected({verify_reason})"}
                    state_diff = "error"
                    root_cause = err_tag
                    history.append(format_history_entry(
                        step, act, "error", error=_history_error(err_tag), error_limit=error_limit,
                    ))
                    note_failure(err_tag)
            else:
                t_execute = time.perf_counter()
                try:
                    if c09_adapter is not None:
                        exec_res = c09_adapter.execute_action(act, elements, pkg, width, height)
                    else:
                        exec_res = execute_action(act, elements, pkg, width=width, height=height)
                except Exception as exc:
                    exec_res = {"ok": False, "error": type(exc).__name__, "detail": f"exec_exception:{type(exc).__name__}:{exc}"}
                if "stage_ms" in exec_res:
                    stage_ms.update(exec_res["stage_ms"])
                    snapshot_age_ms = exec_res["snapshot_age_ms"]
                else:
                    stage_ms["dispatch"] = _since(t_execute)

                t_settle = time.perf_counter()
                time.sleep(settle_s)
                after_nodes = parse(_dump_xml(retries=2) or "")
                stage_ms["settle"] = round((stage_ms["settle"] or 0.0) + _since(t_settle), 1)
                last_nodes, after_pkg = after_nodes, foreground_package(after_nodes) or ""
                after_elems = prune_ui_tree(after_nodes, width, height, max_nodes=max_nodes)
                sig_after = tree_signature(after_elems, after_pkg)
                ui_changed = sig_after != sig_before

                if not exec_res["ok"]:
                    state_diff = "error"
                    root_cause = "loop_repeated_action" if repeat_cnt >= 2 else f"exec_failed:{exec_res['detail']}"
                elif ui_changed:
                    state_diff = "changed"
                    root_cause = "loop_repeated_action" if repeat_cnt >= 2 else "ok"
                else:
                    state_diff = "unchanged"
                    root_cause = "loop_repeated_action" if repeat_cnt >= 2 else "no_ui_change"
                state_diff = exec_res.get("planner_state") or state_diff
                if state_diff == "unchanged" and root_cause == "ok":
                    root_cause = "no_ui_change"

                history.append(
                    format_history_entry(
                        step,
                        act,
                        state_diff,
                        target_label=target_label,
                        error=_history_error(exec_res.get("error", "")),
                        error_limit=error_limit,
                    )
                )
                if exec_res.get("stop"):
                    status = f"stopped:{exec_res['error']}"

        t_telemetry = time.perf_counter()
        telemetry = _read_telemetry(telemetry_fn)
        stage_ms["telemetry"] = _since(t_telemetry)
        step_rec = {
            "run_id": run_id,
            "config": config,
            "task": task,
            "step": step,
            "action_id": f"{run_id}-s{step:02d}",
            "pkg": pkg,
            "raw_node_count": len(raw_nodes),
            "pruned_node_count": len(elements),
            "clk_count": sum(1 for e in elements if e.clickable),
            "edt_count": sum(1 for e in elements if e.editable),
            "prompt_chars": len(full_text),
            "est_tokens": est_tok,
            "actual_prompt_tokens": timings.get("prompt_n"),
            "cache_tokens": timings.get("cache_n"),
            "actual_decode_tokens": timings.get("predicted_n"),
            "wall_ms": wall_ms,
            "prompt_ms": stage_ms["prefill"],
            "decode_ms": stage_ms["decode"],
            "snapshot_age_ms": snapshot_age_ms,
            "stage_ms": stage_ms,
            "telemetry": telemetry,
            "raw_output": raw_out,
            "format_status": parsed["format_status"],
            "parsed_action": parsed["action"],
            "exec_ok": exec_res["ok"],
            "exec_detail": exec_res["detail"],
            "done_verified": done_verified,
            "state_diff": state_diff,
            "ui_changed": sig_after != sig_before,
            "after_pkg": after_pkg,
            "root_cause": root_cause,
        }
        # Null when nothing was executed: `done`, a parse failure, or no adapter.
        step_rec["runtime"] = {
            k: exec_res.get(k)
            for k in ("outcome", "dispatched", "verified", "error", "kind", "recovery", "elapsed_ms")
        } if "outcome" in exec_res else None
        t_sanitize = time.perf_counter()
        step_rec = safe_log_record(step_rec)
        if log_frames:
            step_rec["frame"] = describe_frame(
                goal, pkg, history_before, pruned_all, elements, raw_nodes, (width, height))
        if "stage_ms" in step_rec:
            step_rec["stage_ms"]["sanitize"] = _since(t_sanitize)
        steps_log.append(step_rec)
        if step_log_path is not None:
            step_log_path.parent.mkdir(parents=True, exist_ok=True)
            with step_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(step_rec, ensure_ascii=False) + "\n")
        print(
            f"[Step {step:2d}/{max_steps}] pkg={pkg} nodes={len(raw_nodes)}->{len(elements)} "
            f"(clk={step_rec.get('clk_count')},edt={step_rec.get('edt_count')}) "
            f"tok~{est_tok}(real={timings.get('prompt_n')},cache={timings.get('cache_n')}) {wall_ms:.0f}ms | "
            f"raw={str(step_rec.get('raw_output')).strip()[:70]!r} | diff={state_diff} | cause={step_rec.get('root_cause')}",
            flush=True,
        )
        if status != "max_steps_exceeded":
            break

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    return {
        "run_id": sanitize_log(run_id),
        "config": sanitize_log(config),
        "task": sanitize_log(task),
        "goal": sanitize_log(goal),
        "status": status,
        "final_result": sanitize_log(final_result),
        "steps_taken": len(steps_log),
        "max_steps": max_steps,
        "max_prompt_tokens": max_prompt_tokens,
        "prompt_mode": prompt_mode,
        "history_vocab": history_vocab,
        "history_steps": history_steps,
        "use_grammar": use_grammar,
        "cache_prompt": cache_prompt,
        "execution_backend": backend,
        "total_ms": total_ms,
        "final_frame": describe_frame(
            goal, foreground_package(last_nodes) or "", history,
            prune_ui_tree(last_nodes, width, height, max_nodes=max_nodes), (), last_nodes, (width, height),
        ) if log_frames and last_nodes else None,
        "recovery_events": list(getattr(c09_adapter, "events", ())),
        "steps": steps_log,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goal", required=True, help="Natural language task goal")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Local llama-server URL")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Max planning steps")
    p.add_argument("--max-nodes", type=int, default=48, help="Max pruned UI elements before token budgeting")
    p.add_argument("--max-prompt-tokens", type=int, default=None,
                   help="Estimated token ceiling for system+user prompt (default: 400 for compact, else 500)")
    p.add_argument("--no-grammar", action="store_true", help="Disable GBNF action grammar")
    p.add_argument("--cache-prompt", action="store_true", help="Enable KV prefix caching in llama-server (default: off)")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=2400)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--settle-s", type=float, default=1.6)
    p.add_argument("--dump-only", action="store_true", help="Dump and prune current screen once without calling LLM")
    p.add_argument("--runtime-adapter", action="store_true", help="Execute through a11y_runtime (bridge v0.3.0)")
    p.add_argument("--target-package", default="", help="App the runtime may relaunch during recovery")
    p.add_argument("--allow-package", action="append", default=[], help="Extra package the task may use (repeatable)")
    p.add_argument("--allow-bookmark", action="store_true", help="Permit one-way bookmarking (default: off)")
    p.add_argument("--enable-llm-execution", action="store_true", help="Required with --runtime-adapter (default: off)")
    p.add_argument("--history-vocab", choices=HISTORY_VOCABS, default="v2", help="Must match the planner's training data")
    p.add_argument("--prompt-mode", choices=tuple(PROMPT_MODES), default="v2",
                   help="System prompt; must match the planner's training data (v3 uses compact)")
    p.add_argument("--history-steps", type=int, default=None,
                   help="Newest history entries in the prompt (default: 3 for compact, else 5). v3 was trained with 5")
    p.add_argument("--run-id", default="", help="Label for this run (default: generated)")
    p.add_argument("--task", default="", help="Short task label for the logs, e.g. task1 (default: the goal)")
    p.add_argument("--config", default="", help="Configuration label for the logs, e.g. v2-cache-on")
    p.add_argument("--steps-jsonl", type=Path, default=None, help="Append one sanitized JSON line per step")
    p.add_argument("--no-frames", action="store_true",
                   help="Leave screens out of the step log. They hold all visible text, sanitized")
    p.add_argument("--telemetry", action="store_true", help="Log battery, temperature, memory and process ids per step")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path for step log")
    args = p.parse_args(argv)
    args.max_prompt_tokens, args.history_steps = resolve_prompt_limits(
        args.prompt_mode, args.max_prompt_tokens, args.history_steps)

    if args.dump_only:
        xml = a11y_bridge.dump_xml(retries=2, windows="active", fresh=True)
        raw_nodes = parse(xml or "")
        pkg = foreground_package(raw_nodes) or ""
        pruned_all = prune_ui_tree(raw_nodes, args.width, args.height, max_nodes=args.max_nodes)
        messages, kept = build_planner_messages(
            args.goal, pkg, [], pruned_all, max_prompt_tokens=args.max_prompt_tokens,
            system_prompt=resolve_system_prompt(args.prompt_mode), history_steps=args.history_steps,
        )
        full = messages[0]["content"] + "\n" + messages[1]["content"]
        print(
            f"pkg={pkg} raw={len(raw_nodes)} kept={len(kept)}/{len(pruned_all)} "
            f"clk={sum(e.clickable for e in kept)} edt={sum(e.editable for e in kept)} "
            f"chars={len(full)} est_tokens={estimate_tokens(full)}"
        )
        print(messages[1]["content"])
        return 0

    adapter = None
    if args.runtime_adapter:
        if not args.enable_llm_execution:
            p.error("--runtime-adapter also needs --enable-llm-execution")
        from permission_guard import PermissionGuard
        from runtime_adapter import A11yRuntimeAdapter
        adapter = A11yRuntimeAdapter(
            PermissionGuard(bookmark_allowed=args.allow_bookmark),
            target_package=args.target_package,
            allowed_packages=args.allow_package,
            execution_enabled=True,
        )

    telemetry_fn = None
    if args.telemetry:
        from device_telemetry import device_telemetry as telemetry_fn

    ok, msg = health(args.base_url)
    if not ok:
        raise SystemExit(f"llama-server unavailable at {args.base_url}: {msg}")

    report = run_task_loop(
        args.goal,
        base_url=args.base_url,
        max_steps=args.max_steps,
        max_nodes=args.max_nodes,
        max_prompt_tokens=args.max_prompt_tokens,
        use_grammar=not args.no_grammar,
        cache_prompt=args.cache_prompt,
        width=args.width,
        height=args.height,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        settle_s=args.settle_s,
        c09_adapter=adapter,
        history_vocab=args.history_vocab,
        prompt_mode=args.prompt_mode,
        history_steps=args.history_steps,
        run_id=args.run_id,
        task=args.task,
        config=args.config,
        step_log_path=args.steps_jsonl,
        telemetry_fn=telemetry_fn,
        log_frames=not args.no_frames,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "goal": report["goal"],
        "status": report["status"],
        "final_result": report["final_result"],
        "steps_taken": report["steps_taken"],
        "total_ms": report["total_ms"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
