#!/usr/bin/env python3
"""
PocketGUI-VLM Multi-Step Social Media Controller (Douyin / Xiaohongshu / Bilibili / Kuaishou).

Built on T6 (ui_tree.py + router.py) + T7 (agent_step.py SafetyGuard) + T3 (llm_client.py):
  - L1 UI tree rule match for opening an app and locating "收藏"
  - L2 text-only semantic decision via persistent llama-server + GBNF or keyword match
  - L3 optional visual proposal; automatic saves require a verifiable control
  - Human-like randomized dwell & swipe trajectory, max-video cap, SafetyGuard, and --dry-run mode

Examples:
  # Dry-run on current Douyin feed (keyword mode, no tapping/swiping):
  python social_agent.py --keywords "AI,大模型,端侧,机器人" --max-videos 5 --dry-run

  # Live run: open Douyin, browse 8 videos, auto-favorite videos matching keywords:
  python social_agent.py --app 抖音 --keywords "AI,大模型,端侧,具身" --max-videos 8

  # Live run with persistent llama-server semantic judgment (no ViT overhead):
  python social_agent.py --app 抖音 --topic "关于AI大模型、端侧部署或程序员求职的干货" --use-llm --max-videos 8
"""

import argparse
import base64
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from contextvars import ContextVar
from http.client import HTTPException
from pathlib import Path
from typing import Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_step import guard  # noqa: E402
from app_adapters import ContentItem, GridCard, get_adapter, is_already_saved, save_state  # noqa: E402
from llm_client import DEFAULT_BASE_URL, chat, health, infer_gui  # noqa: E402
from router import Decision, decide  # noqa: E402
from scoring import parse_answer  # noqa: E402
from ui_tree import (  # noqa: E402
    Node,
    adb,
    candidates,
    dump_xml,
    foreground_package,
    norm,
    parse,
    ui_backend as configured_ui_backend,
)

APP_PACKAGE_MAP = {
    "抖音": "com.ss.android.ugc.aweme",
    "小红书": "com.xingin.xhs",
    "哔哩哔哩": "tv.danmaku.bili",
    "B站": "tv.danmaku.bili",
    "快手": "com.smile.gifmaker",
}

SAVE_DECISION_GRAMMAR = (
    'root ::= "{\\"save\\": " bool "}"\n'
    'bool ::= "true" | "false"'
)


def get_screen_size() -> Tuple[int, int]:
    out = adb("shell", "wm", "size").decode("utf-8", "replace")
    m = re.findall(r"(\d+)x(\d+)", out)
    if not m:
        return 1080, 2400
    return int(m[-1][0]), int(m[-1][1])


def human_swipe_next(width: int, height: int, dry_run: bool = False) -> Tuple[int, int, int, int, int]:
    """Perform a human-like upward swipe to advance to the next video."""
    x1 = int(width * random.uniform(0.46, 0.56))
    x2 = x1 + random.randint(-28, 28)
    y1 = int(height * random.uniform(0.76, 0.83))
    y2 = int(height * random.uniform(0.18, 0.26))
    dur_ms = random.randint(240, 380)
    if not dry_run:
        adb("shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(dur_ms))
    return x1, y1, x2, y2, dur_ms


def tap_point(x: int, y: int, dry_run: bool = False) -> None:
    if not dry_run:
        adb("shell", "input", "tap", str(x), str(y))


def _resolve_backend(ui_backend: Optional[str] = None) -> str:
    if ui_backend:
        b = ui_backend.strip().lower()
        if b not in ("uiautomator", "a11y"):
            raise ValueError(f"Unsupported ui_backend: {ui_backend!r}")
        return b
    return configured_ui_backend()


def _dump_tree(retries: int = 2, ui_backend: Optional[str] = None) -> Optional[str]:
    if _resolve_backend(ui_backend) == "a11y":
        import a11y_bridge
        return a11y_bridge.dump_xml(retries=retries, windows="active", fresh=True)
    return dump_xml(retries=retries)


def _click_node(
    node: Node,
    nodes: Sequence[Node],
    pkg: str,
    width: int,
    height: int,
    dry_run: bool = False,
    ui_backend: Optional[str] = None,
) -> Tuple[bool, str]:
    """Dispatch click via `a11y_bridge.click` (no raw XY fallback) when backend=='a11y', else `tap_point`."""
    if dry_run:
        return True, "dry_run"
    if _resolve_backend(ui_backend) != "a11y":
        tap_point(*node.center)
        return True, "adb_tap"
    from a11y_executor import A11yActionRejected, A11yReceiptUncertain, click_node_a11y

    try:
        res = _dispatch_action(click_node_a11y, node, nodes, width, height, expected_pkg=pkg, readback=False)
        return True, str(res.get("status") or "a11y_clicked")
    except A11yActionRejected as exc:
        return False, f"a11y_{exc.reason}"
    except A11yReceiptUncertain:
        # Action may have fired on device; caller must observe state rather than re-clicking.
        return True, "a11y_unconfirmed"


def _advance_page(
    nodes: Sequence[Node],
    pkg: str,
    width: int,
    height: int,
    dry_run: bool = False,
    ui_backend: Optional[str] = None,
) -> Tuple[bool, str]:
    """Advance feed/grid: `a11y_bridge.scroll(forward)` under `a11y`, `human_swipe_next` under `uiautomator`."""
    if dry_run:
        return True, "dry_run_scroll"
    if _resolve_backend(ui_backend) != "a11y":
        human_swipe_next(width, height)
        return True, "adb_swipe"
    from a11y_executor import A11yActionRejected, A11yReceiptUncertain, scroll_nodes_a11y

    try:
        bounds = None
        if _SESSION.get() and pkg == APP_PACKAGE_MAP["抖音"]:
            # Nested full-window pagers can share bounds. Target only the inner feed.
            pagers = [n for n in nodes if n.flag("scrollable") and n.flag("enabled")
                      and n.attr.get("class", "").split(".")[-1] == "ViewPager"
                      and n.bounds[0] == 0 and n.bounds[2] == width
                      and n.bounds[3] - n.bounds[1] > height * .65]
            if len(pagers) > 1:
                import a11y_bridge
                from a11y_executor import dispatch_a11y_result
                videos = [n for n in pagers if n.attr.get("content-desc") == "视频"]
                if len(videos) != 1 or not _same_app(nodes, pkg):
                    return False, "ambiguous_pager"
                dispatch_a11y_result(_dispatch_action(a11y_bridge.scroll,
                    pkg, "forward", bounds=videos[0].bounds, label="视频", readback=False))
                return True, "a11y_scrolled"
            if len(pagers) != 1:
                return False, "missing_pager"
            bounds = pagers[0].bounds
        res = _dispatch_action(scroll_nodes_a11y, nodes, expected_pkg=pkg, direction="forward", readback=False,
                                **({"bounds": bounds} if bounds is not None else {}))
        return True, str(res.get("status") or "a11y_scrolled")
    except (A11yActionRejected, A11yReceiptUncertain) as exc:
        # Douyin search-result vertical ViewPager often lacks ACTION_SCROLL_FORWARD in a11y
        # (returns target_missing), while the outer DmtViewPager is horizontal (author profile).
        # Fall back to a pure vertical swipe ONLY inside verified Douyin player controls.
        if (pkg == APP_PACKAGE_MAP["抖音"] and _same_app(nodes, pkg)
                and _player_controls(nodes, width, height)):
            human_swipe_next(width, height)
            return True, "douyin_vertical_swipe"
        return False, f"a11y_scroll_{getattr(exc, 'reason', str(exc))}"


def _navigate_back(pkg: str, dry_run: bool = False, ui_backend: Optional[str] = None) -> bool:
    """Navigate back: `a11y_bridge.back` under `a11y`, `keyevent 4` under `uiautomator`."""
    if dry_run:
        return True
    if _resolve_backend(ui_backend) != "a11y":
        adb("shell", "input", "keyevent", "4", timeout=5)
        return True
    from a11y_executor import A11yActionRejected, A11yReceiptUncertain, back_a11y

    try:
        _dispatch_action(back_a11y, expected_pkg=pkg, readback=False)
        return True
    except (A11yActionRejected, A11yReceiptUncertain):
        return False


def dump_xml_safe(
    pkg: Optional[str],
    width: int,
    height: int,
    dry_run: bool = False,
    ui_backend: Optional[str] = None,
) -> Optional[str]:
    """Read UI XML without any blind taps or side effects."""
    del pkg, width, height, dry_run
    return _dump_tree(retries=2, ui_backend=ui_backend)


def dumpsys_foreground_package() -> Optional[str]:
    """Lightweight foreground package check via `dumpsys window` (no uiautomator, no taps)."""
    try:
        out = adb("shell", "dumpsys", "window", timeout=8).decode("utf-8", "replace")
    except Exception:
        return None
    for line in out.splitlines():
        if "mCurrentFocus" in line or "mFocusedApp" in line:
            m = re.search(r"\b([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)+)/", line)
            if m:
                return m.group(1)
    return None


def find_adb_keyboard_ime() -> Optional[str]:
    """Return the ADBKeyBoard IME id if installed (e.g. 'com.android.adbkeyboard/.AdbIME')."""
    try:
        out = adb("shell", "ime", "list", "-a", "-s", timeout=8).decode("utf-8", "replace")
        for line in out.splitlines():
            s = line.strip()
            if "adbkeyboard" in s.lower():
                return s
    except Exception:
        pass
    return None


def has_adb_keyboard() -> bool:
    """Check whether ADBKeyBoard IME is installed on the connected device."""
    return find_adb_keyboard_ime() is not None


def input_search_text(query: str, dry_run: bool = False) -> Tuple[bool, str]:
    """Input query via ADBKeyBoard when installed (reliable clear + Unicode/spaces + auto IME restore), else ASCII input."""
    q = query.strip()
    if not q:
        return False, "empty_query"
    if dry_run:
        return True, "dry_run_input"
    adb_ime = find_adb_keyboard_ime()
    if adb_ime:
        orig_ime = ""
        try:
            orig_ime = adb("shell", "settings", "get", "secure", "default_input_method", timeout=5).decode("utf-8", "replace").strip()
        except Exception:
            pass
        switched = False
        try:
            if orig_ime != adb_ime:
                _dispatch_action(adb, "shell", "ime", "enable", adb_ime, timeout=8, count=False)
                _dispatch_action(adb, "shell", "ime", "set", adb_ime, timeout=8, count=False)
                switched = True
                time.sleep(0.4)
            b64 = base64.b64encode(q.encode("utf-8")).decode("ascii")
            _dispatch_action(adb, "shell", "am", "broadcast", "-a", "ADB_CLEAR_TEXT", timeout=8, count=False)
            time.sleep(0.15)
            _dispatch_action(adb, "shell", "am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", b64, timeout=8, count=False)
            time.sleep(0.3)
        finally:
            if switched and orig_ime and orig_ime != "null":
                try:
                    adb("shell", "ime", "set", orig_ime, timeout=8)
                except Exception:
                    pass
        return True, "adb_keyboard_b64"
    if q.isascii():
        safe = q.replace(" ", "%s")
        _dispatch_action(adb, "shell", "input", "text", safe, timeout=8, count=False)
        return True, "ascii_input"
    return False, "chinese_input_requires_adbkeyboard"


_DOUYIN_SAFE_POPUP_LABELS = (
    "跳过", "跳过广告", "我知道了", "以后再说", "稍后再说", "暂不升级", "暂不更新", "下次再说", "暂不开启",
)


def _find_douyin_popup_dismiss(nodes: Sequence[Node], width: int, height: int) -> Optional[Node]:
    """Find a safe startup/upgrade/teen/splash dismiss control in Douyin."""
    pkg = APP_PACKAGE_MAP["抖音"]
    cands = [c for c in candidates(nodes, width, height) if c.attr.get("package") == pkg]
    for c in cands:
        labels = [lbl.strip() for lbl in c.labels()]
        if any(lbl in _DOUYIN_SAFE_POPUP_LABELS or re.fullmatch(r"跳过\s*\d*[sS秒]?", lbl) for lbl in labels):
            return c
    # Only consider generic '关闭' when neither player controls nor top search entry are visible (modal popup)
    adapter = get_adapter(pkg)
    if not _player_controls(nodes, width, height) and adapter.find_search_entry(nodes, width, height) is None:
        for c in cands:
            if any(lbl.strip() in ("关闭", "关闭弹窗") for lbl in c.labels()):
                return c
    return None


def _prepare_douyin_ready(pkg: str, width: int, height: int, ui_backend: str = "a11y") -> List[Node]:
    """Wait for cold-launched Douyin to settle and auto-dismiss safe splash/upgrade/teen popups."""
    adapter = get_adapter(pkg)
    last_nodes: List[Node] = []
    for _ in range(7):
        raw = _dump_tree(retries=2, ui_backend=ui_backend) or ""
        nodes = parse(raw)
        if not nodes or not _same_app(nodes, pkg):
            time.sleep(1.0)
            continue
        last_nodes = nodes
        popup = _find_douyin_popup_dismiss(nodes, width, height)
        if popup is not None:
            verdict = guard({"action": "click", "reversible": True}, popup, pkg, allowed_pkgs={pkg})
            if verdict == "allow":
                _click_node(popup, nodes, pkg, width, height, dry_run=False, ui_backend=ui_backend)
                time.sleep(1.2)
                continue
        if (adapter.find_search_entry(nodes, width, height) is not None
                or adapter.find_search_input(nodes, width, height) is not None
                or _player_controls(nodes, width, height)):
            return nodes
        time.sleep(1.0)
    if not last_nodes:
        raise SocialStop("unreadable_or_changed")
    return last_nodes


def _douyin_enter_search_video(
    pkg: str,
    width: int,
    height: int,
    backend: str,
) -> Tuple[bool, str]:
    """From Douyin search results, switch to '视频' tab if available and tap the first real video card."""
    res_xml = _dump_tree(retries=2, ui_backend=backend)
    if not res_xml:
        return False, "search_results_unreadable"
    res_nodes = parse(res_xml)
    if not _same_app(res_nodes, pkg):
        return False, f"left_app_after_search:{foreground_package(res_nodes)}"
    if _player_controls(res_nodes, width, height):
        return True, "already_in_player"

    # Prefer switching to the '视频' tab so results are pure videos (no AI summary/goods/live cards)
    video_tab = next(
        (
            c for c in candidates(res_nodes, width, height)
            if c.attr.get("package") == pkg
            and c.bounds[1] < int(height * 0.22)
            and any(lbl.strip() == "视频" for lbl in c.labels())
        ),
        None,
    )
    if video_tab is not None and not video_tab.flag("selected"):
        if guard({"action": "click", "reversible": True}, video_tab, pkg, allowed_pkgs={pkg}) == "allow":
            ok_tab, _ = _click_node(video_tab, res_nodes, pkg, width, height, dry_run=False, ui_backend=backend)
            if ok_tab:
                time.sleep(1.8)
                res_nodes = parse(_dump_tree(retries=2, ui_backend=backend) or "")
                if not _same_app(res_nodes, pkg):
                    return False, "left_app_after_video_tab"

    # Pick first real 2-column video card (exclude live/ad/图文/商品/prompt cards)
    skip_words = ("直播", "广告", "赞助", "立即下载", "立即打开", "图文", "商品", "继续追问", "相关搜索")
    grid_cards = [
        c for c in candidates(res_nodes, width, height)
        if c.attr.get("package") == pkg
        and c.bounds[1] >= int(height * 0.16)
        and c.bounds[3] <= int(height * 0.96)
        and int(width * 0.30) <= (c.bounds[2] - c.bounds[0]) <= int(width * 0.56)
        and (c.bounds[3] - c.bounds[1]) >= int(height * 0.14)
        and c.labels()
        and not any(m in " ".join(c.labels()) for m in skip_words)
    ]
    if not grid_cards:
        return False, "search_card_not_found"
    ordered = sorted(grid_cards, key=lambda c: (c.bounds[1], c.bounds[0]))
    for card in ordered[:2]:
        verdict = guard({"action": "click", "reversible": True}, card, pkg, allowed_pkgs={pkg})
        if verdict != "allow":
            continue
        ok_card, card_msg = _click_node(card, res_nodes, pkg, width, height, dry_run=False, ui_backend=backend)
        if not ok_card:
            continue
        time.sleep(2.0)
        after_nodes = parse(_dump_tree(retries=2, ui_backend=backend) or "")
        if _same_app(after_nodes, pkg) and _player_controls(after_nodes, width, height):
            return True, "entered_video_player"
        res_nodes = after_nodes if _same_app(after_nodes, pkg) else res_nodes
    return False, "search_video_player_not_entered"


def perform_search(
    query: str,
    pkg: str,
    width: int,
    height: int,
    dry_run: bool = False,
    ui_backend: Optional[str] = None,
    enter_video: bool = True,
) -> Tuple[bool, str]:
    """Open the in-app search bar, type query, and submit search (safe & reversible)."""
    backend = _resolve_backend(ui_backend)
    xml = _dump_tree(ui_backend=backend)
    if not xml:
        return False, "dump_failed"
    nodes = parse(xml)
    if foreground_package(nodes) != pkg:
        return False, f"wrong_package:{foreground_package(nodes)}"
    adapter = get_adapter(pkg)

    # Step 1: If not already on search input page, tap the top-bar search icon
    edit_box = adapter.find_search_input(nodes, width, height)
    if edit_box is None:
        entry = adapter.find_search_entry(nodes, width, height)
        if entry is None:
            return False, "search_entry_not_found"
        verdict = guard({"action": "click", "reversible": True}, entry, pkg, allowed_pkgs={pkg})
        if verdict != "allow":
            return False, f"guard_{verdict}"
        if _SESSION.get() is None:
            print(f"[Search] 点击搜索入口 -> {entry.center} (dry_run={dry_run}, backend={backend})")
        if dry_run:
            return True, "dry_run_search"
        ok_click, click_msg = _click_node(entry, nodes, pkg, width, height, dry_run=False, ui_backend=backend)
        if not ok_click:
            return False, f"search_entry_{click_msg}"
        time.sleep(1.4)
        nodes = parse(_dump_tree(ui_backend=backend) or "")
        if foreground_package(nodes) != pkg:
            return False, "left_app_after_search_entry"
        edit_box = adapter.find_search_input(nodes, width, height)

    if edit_box is None:
        return False, "search_input_not_found"

    # Step 2: Focus EditText if needed, then type query
    if not edit_box.flag("focused") and not dry_run:
        ok_focus, focus_msg = _click_node(edit_box, nodes, pkg, width, height, dry_run=False, ui_backend=backend)
        if not ok_focus:
            return False, f"search_focus_{focus_msg}"
        time.sleep(0.5)

    if _SESSION.get() is not None:
        fresh = _social_read(pkg)
        focused = adapter.find_search_input(fresh, width, height)
        if not focused or not focused.flag("focused") or focused.flag("password"):
            return False, "unverified_search_focus"
        _before_action()
    ok_in, mode = input_search_text(query, dry_run=dry_run)
    if not ok_in:
        return False, mode
    if dry_run:
        return True, "dry_run_search"

    time.sleep(0.6)
    # Step 3: Tap '搜索' submit button if present, else press Enter (in uiautomator mode only)
    nodes2 = parse(_dump_tree(ui_backend=backend) or "")
    if _SESSION.get() is not None:
        typed = adapter.find_search_input(nodes2, width, height)
        value = typed.attr.get("text", "") if typed else ""
        if pkg == APP_PACKAGE_MAP["小红书"]:
            value = re.sub(r"^搜索[,，] *", "", value)
        if not _same_app(nodes2, pkg) or not typed or value != query:
            return False, "search_text_mismatch"
    submit = adapter.find_search_submit(nodes2, width, height)
    if submit is not None:
        verdict = guard({"action": "click", "reversible": True}, submit, pkg, allowed_pkgs={pkg})
        if verdict == "allow":
            if _SESSION.get() is None:
                print(f"[Search] 输入「{query}」({mode}) -> 点击搜索按钮 {submit.center}")
            ok_sub, sub_msg = _click_node(submit, nodes2, pkg, width, height, dry_run=False, ui_backend=backend)
            if not ok_sub:
                return False, f"search_submit_{sub_msg}"
            time.sleep(2.5)
            return True, f"searched:{mode}:button"

    if backend == "a11y":
        if pkg != APP_PACKAGE_MAP["抖音"]:
            return False, "search_submit_not_found_a11y"
        # Douyin's top-right '搜索' TextView is non-clickable in Accessibility; submit via IME Enter.
        _dispatch_action(adb, "shell", "input", "keyevent", "66", timeout=8)
        time.sleep(2.2)
        check_nodes = parse(_dump_tree(retries=2, ui_backend=backend) or "")
        still_input = adapter.find_search_input(check_nodes, width, height)
        has_tabs = any(
            c.bounds[1] < int(height * 0.22) and any(lbl.strip() in ("综合", "视频") for lbl in c.labels())
            for c in candidates(check_nodes, width, height)
        )
        if still_input is not None and still_input.flag("focused") and not has_tabs and not _player_controls(check_nodes, width, height):
            _dispatch_action(adb, "shell", "input", "keyevent", "84", timeout=8)
            time.sleep(2.0)
        if enter_video:
            ok_v, msg_v = _douyin_enter_search_video(pkg, width, height, backend)
            if not ok_v:
                return False, msg_v
            return True, f"searched:{mode}:enter_video"
        return True, f"searched:{mode}:enter"

    print(f"[Search] 输入「{query}」({mode}) -> 发送回车键")
    adb("shell", "input", "keyevent", "66", timeout=8)
    time.sleep(2.2)

    # Douyin/Kuaishou search results page is often a 2-column grid lacking the right-side save button
    # until entering a full-screen video player. Never blind-tap fixed coordinates when unreadable.
    if pkg in ("com.ss.android.ugc.aweme", "com.smile.gifmaker") and enter_video:
        ok_v, msg_v = _douyin_enter_search_video(pkg, width, height, backend)
        if not ok_v:
            return False, msg_v
        return True, f"searched:{mode}:enter_video"

    return True, f"searched:{mode}:enter"


def _save_control(node: Node) -> bool:
    """Accept action labels including MIUI/Bilibili counters, not captions or 收藏夹 links."""
    rid = node.attr.get("resource-id", "").split("/")[-1].lower()
    if rid == "frame_fav":
        return True
    return any(
        re.fullmatch(r"(?:(?:已|未)选中[,，\s]*)?(?:已|未|取消)?收藏[\d.万亿wWkK+\s]*(?:[,，\s]*按钮)?", label)
        or re.fullmatch(r"(?:un)?favorite(?:[,，\s]*[\d.万亿wWkK]+个?favorite)?", label.strip(), re.IGNORECASE)
        for label in node.labels()
    )


def find_save_button(
    nodes: Sequence[Node],
    width: int,
    height: int,
    llm_select=None,
    vision_ground=None,
) -> Decision:
    """Locate the favorite/collect ('收藏') button via L1 -> L2 -> L3."""
    pkg = foreground_package(nodes)
    is_feed_app = pkg in ("com.ss.android.ugc.aweme", "com.smile.gifmaker")
    save_hits = [
        c for c in candidates(nodes, width, height)
        if c.attr.get("package", "") == pkg
        and _save_control(c)
        and (not is_feed_app or (c.bounds[1] < int(height * 0.90) and c.center[0] >= int(width * 0.72)))
    ]
    if len(save_hits) == 1:
        return Decision("tree_rule", save_hits[0].center, save_hits[0], candidate_count=1)
    if not save_hits:
        return Decision("fail", candidate_count=0)
    return decide(
        instruction="点击收藏按钮",
        target=None,
        nodes=save_hits,
        width=width,
        height=height,
        llm_select=llm_select,
        vision_ground=vision_ground,
    )


def _same_app(nodes: Sequence[Node], pkg: str) -> bool:
    return foreground_package(nodes) == pkg and all(
        n.attr.get("package", "") in ("", pkg)
        or (n.attr.get("package") == "com.android.systemui" and not n.actionable)
        for n in nodes if n.area
    )


def _comment_panel(nodes: Sequence[Node], width: int, height: int) -> str:
    """Only an empty Douyin composer plus a separate heading justifies Back."""
    heading = composer = False
    for n in nodes:
        if n.attr.get("package") != APP_PACKAGE_MAP["抖音"] or not n.area:
            continue
        text = n.attr.get("text", "").strip()
        label = text or n.attr.get("content-desc", "").strip()
        if n.attr.get("class", "").endswith("EditText"):
            if (_SESSION.get() and not n.flag("focused") and n.bounds[1] >= height * .92
                    and n.attr.get("resource-id", "").endswith(":id/exa")
                    and _player_controls(nodes, width, height)):
                continue
            if text or n.flag("focused"):
                return "blocked"
            composer |= n.center[1] >= height * 0.75
        elif n.center[1] >= height * 0.75 and label in ("留下你的精彩评论吧", "说点什么吧", "发条评论"):
            composer = True
        elif n.center[0] < width * 0.75 and n.center[1] < height * 0.75:
            heading |= bool(re.fullmatch(r"(?:全部评论|共?[\d.万+]+\s*条评论)", label))
    if heading and composer:
        return "empty"
    return "blocked" if heading or composer else "none"


def _player_controls(nodes, width, height):
    """A package match alone also includes profile, search and message screens."""
    return any(
        n.attr.get("package") == APP_PACKAGE_MAP["抖音"]
        and n.center[0] >= width * 0.72 and n.bounds[1] < height * 0.90
        and (_save_control(n) or any(re.match(r"^(?:点赞|评论|分享)[，,\s\d]", s) for s in n.labels()))
        for n in candidates(nodes, width, height)
    )


def _read_browse_page(pkg, width, height, dry_run, ui_backend: Optional[str] = None):
    """One bounded re-read for a missing tree. Package evidence alone never authorizes a swipe."""
    for attempt in range(2):
        try:
            nodes = parse(dump_xml_safe(pkg, width, height, dry_run=dry_run, ui_backend=ui_backend) or "")
        except (OSError, subprocess.SubprocessError):
            nodes = []
        if nodes:
            actual = foreground_package(nodes)
            if actual not in APP_PACKAGE_MAP.values() or not _same_app(nodes, pkg or actual):
                return [], "app_changed"
            return nodes, ""
        if attempt or not pkg or dumpsys_foreground_package() != pkg:
            break
        time.sleep(0.4)
    return [], "unreadable"


def _browse_page(pkg, width, height, dry_run, ui_backend: Optional[str] = None):
    nodes, error = _read_browse_page(pkg, width, height, dry_run, ui_backend=ui_backend)
    if error or foreground_package(nodes) != APP_PACKAGE_MAP["抖音"]:
        return nodes, error
    panel = _comment_panel(nodes, width, height)
    if panel == "none":
        return (nodes, "") if _player_controls(nodes, width, height) else ([], "not_feed")
    if dry_run or panel != "empty":
        return [], "comment_needs_human"
    pkg = APP_PACKAGE_MAP["抖音"]
    fresh, error = _read_browse_page(pkg, width, height, dry_run, ui_backend=ui_backend)
    if error or _comment_panel(fresh, width, height) != "empty":
        return [], error or "comment_changed"
    try:
        if not _navigate_back(pkg, dry_run=False, ui_backend=ui_backend):
            return [], "back_unconfirmed"
    except (OSError, subprocess.SubprocessError):
        return [], "back_unconfirmed"
    time.sleep(0.6)
    feed, error = _read_browse_page(pkg, width, height, dry_run, ui_backend=ui_backend)
    if error or _comment_panel(feed, width, height) != "none" or not _player_controls(feed, width, height):
        return [], error or "back_unconfirmed"
    return feed, "comment_recovered"


def _xhs_star_state(button):
    """Narrow visual corroboration for XHS dark-mode counters with no checked bit.

    Inspect only a known star layout in memory. Unknown scale, occlusion or color
    must not authorize a toggle. Coordinates are local probes, never click targets.
    """
    if (not button or button.attr.get("package") != APP_PACKAGE_MAP["小红书"]
            or button.attr.get("class") != "android.widget.Button"
            or button.bounds != (682, 2202, 869, 2356)
            or not re.fullmatch(r"收藏 [0-9]+", button.attr.get("content-desc", "").strip())):
        return "unknown"
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(adb("exec-out", "screencap", "-p", timeout=5))) as screen:
            if screen.size != (1080, 2400):
                return "unknown"
            icon = screen.crop(button.bounds).convert("RGB")
    except (ImportError, OSError, subprocess.SubprocessError):
        return "unknown"
    return _star_pixels(icon)


def _star_pixels(icon):
    # Require the ten vertices of a hollow neutral star, including its valleys.
    def neutral(x, y):
        r, g, b = icon.getpixel((x, y))
        return min(r, g, b) > 145 and max(r, g, b) - min(r, g, b) < 25

    vertices = [(54, 46), (65, 62), (85, 69), (72, 85), (75, 106),
                (54, 99), (34, 106), (36, 85), (23, 69), (44, 63)]
    core = [icon.getpixel((x, y)) for x in range(45, 64, 3) for y in range(68, 90, 3)]
    if all(max(rgb) < 80 for rgb in core) and all(
            any(neutral(x + dx, y + dy) for dx in range(-3, 4) for dy in range(-3, 4))
            for x, y in vertices):
        return "unsaved"
    return "unknown"


def save_current_item(
    item: ContentItem,
    pkg: str,
    decision: Decision,
    width: int,
    height: int,
    dry_run: bool,
    allow_ambiguous_save: bool = False,
    ui_backend: Optional[str] = None,
    evidence=None,
) -> str:
    """Recheck content and button before a toggle, then verify without retrying the tap."""
    backend = _resolve_backend(ui_backend)
    if decision.point is None:
        return "save_button_not_found"
    if pkg == APP_PACKAGE_MAP["抖音"]:
        allow_ambiguous_save = False
    st = save_state(decision.node)
    if st == "saved":
        return "already_saved"
    visual = (st == "unknown" and pkg == APP_PACKAGE_MAP["小红书"] and backend == "a11y"
              and not dry_run and _SESSION.get() is not None and evidence is not None
              and evidence.get("model") is True and evidence.get("keyword") is True)
    if st == "unknown" and not allow_ambiguous_save and not visual:
        return "save_state_unknown"
    if not decision.node or not (item.title or item.caption):
        return "unverified_target"
    if dry_run:
        return "dry_run_save"

    adapter = get_adapter(pkg)

    def observe_button() -> Tuple[Optional[Node], Sequence[Node]]:
        try:
            nodes = parse(_dump_tree(retries=2, ui_backend=backend) or "")
        except (OSError, subprocess.SubprocessError):
            return None, ()
        if not _same_app(nodes, pkg) or not adapter.is_detail_page(nodes, width, height):
            return None, nodes
        if pkg == APP_PACKAGE_MAP["抖音"] and _comment_panel(nodes, width, height) != "none":
            return None, nodes
        current = (_social_item(adapter, nodes, width, height) if _SESSION.get()
                   else adapter.parse_feed_item(nodes, width, height))
        if current.is_ad or current.is_live:
            return None, nodes
        if (current.author, current.title, current.caption) != (item.author, item.title, item.caption):
            return None, nodes
        hits = [
            node for node in candidates(nodes, width, height)
            if node.attr.get("package") == pkg and node.contains(*decision.point) and _save_control(node)
        ]
        return (hits[0], nodes) if len(hits) == 1 else (None, nodes)

    button, fresh_nodes = observe_button()
    if not button:
        return "stale_target"
    btn_st = save_state(button)
    if visual and btn_st == "unknown":
        btn_st = _xhs_star_state(button)
        if btn_st == "unsaved":
            button, fresh_nodes = observe_button()
            if (not button or button.bounds != decision.node.bounds or save_state(button) != "unknown"
                    or button.attr.get("content-desc") != decision.node.attr.get("content-desc")):
                return "stale_target"
    if evidence is not None:
        evidence.update(before=btn_st, source="star" if visual else "a11y")
    if btn_st == "saved":
        return "already_saved"
    if btn_st != "unsaved" and not allow_ambiguous_save:
        return "save_state_unknown"
    verdict = guard({"action": "click"}, button, pkg, allowed_pkgs={pkg})
    if verdict != "allow":
        return f"guard_{verdict}"
    try:
        ok_click, click_msg = _click_node(button, fresh_nodes, pkg, width, height, dry_run=False, ui_backend=backend)
        if not ok_click:
            return click_msg
    except (OSError, subprocess.SubprocessError):
        # The device may already have applied the toggle. Only read back.
        pass
    time.sleep(0.6)
    for attempt in range(3 if evidence is not None else 1):
        if attempt:
            time.sleep(.65)
        after, _ = observe_button()
        state = save_state(after)
        if evidence is not None:
            evidence["after"] = state
        if state == "saved":
            return "saved"
    return "save_unconfirmed"


def _keyword_matches(raw_blob: str, norm_blob: str, kw: str) -> bool:
    kw_s = kw.strip()
    if not kw_s:
        return False
    # For short ASCII-only keywords (e.g. "AI", "ML", "VR"), avoid matching inside unrelated words like "Gmail"
    if kw_s.isascii() and kw_s.isalpha() and len(kw_s) <= 3:
        pat = rf"(?<![A-Za-z]){re.escape(kw_s)}(?![A-Za-z])"
        return re.search(pat, raw_blob, re.IGNORECASE) is not None
    nk = norm(kw_s)
    return bool(nk) and (nk in norm_blob)


def judge_content_keywords(page_texts: Sequence[str], keywords: Sequence[str]) -> Tuple[bool, str]:
    raw_blob = " ".join(page_texts)
    norm_blob = norm(raw_blob)
    matched = [kw for kw in keywords if _keyword_matches(raw_blob, norm_blob, kw)]
    if matched:
        return True, f"keyword_match:{','.join(matched)}"
    return False, "no_keyword_match"


def judge_content_llm(
    page_texts: Sequence[str],
    topic: str,
    base_url: str = DEFAULT_BASE_URL,
) -> Tuple[bool, str, float]:
    """Pure-text semantic relevance check via persistent llama-server + GBNF."""
    from scripts.build_b03_text_data import format_social_prompt

    prompt = format_social_prompt(topic, page_texts)
    content, timings, wall_s = chat(
        messages=[{"role": "user", "content": prompt}],
        grammar=SAVE_DECISION_GRAMMAR,
        timeout=35 if _SESSION.get() is not None else 180,
        max_tokens=16,
        temperature=0.0,
        cache_prompt=_SESSION.get() is None,
        base_url=base_url,
    )
    try:
        result = json.loads(content)
        save = isinstance(result, dict) and set(result) == {"save"} and result["save"] is True
    except (ValueError, TypeError):
        save = False
    reason = f"llm_save={save} (prompt={timings.get('prompt_ms')}ms, decode={timings.get('predicted_ms')}ms)"
    return save, reason, round(wall_s * 1000.0, 1)


def open_app_if_requested(
    app_name: str, width: int, height: int, dry_run: bool, ui_backend: Optional[str] = None,
) -> bool:
    """Open target app via L1 UI tree on home screen (or monkey launch fallback if not on current page)."""
    backend = _resolve_backend(ui_backend)
    xml = _dump_tree(ui_backend=backend)
    if xml:
        nodes = parse(xml)
        pkg = foreground_package(nodes)
        target_pkg = APP_PACKAGE_MAP.get(app_name, "")
        if target_pkg and pkg == target_pkg:
            print(f"[Open] 已在目标 App ({app_name} / {pkg}) 内，无需重新打开。")
            return True
        dec = decide(f"打开{app_name}", app_name, nodes, width, height)
        if pkg == "com.miui.home" and dec.layer == "tree_rule" and dec.point is not None and dec.node is not None:
            verdict = guard({"action": "click", "reversible": True}, dec.node, pkg)
            if verdict == "allow":
                print(f"[Open] L1 命中桌面图标「{app_name}」-> {dec.point} (dry_run={dry_run}, backend={backend})")
                ok_open, _ = _click_node(dec.node, nodes, pkg, width, height, dry_run=dry_run, ui_backend=backend)
                if ok_open:
                    if not dry_run:
                        time.sleep(3.0)
                    return True
    # Direct package launch fallback (reliable even if app icon is on another launcher page)
    target_pkg = APP_PACKAGE_MAP.get(app_name)
    if target_pkg:
        print(f"[Open] 当前页未见「{app_name}」图标，通过包名启动 {target_pkg} (dry_run={dry_run})")
        if not dry_run:
            adb("shell", "monkey", "-p", target_pkg, "-c", "android.intent.category.LAUNCHER", "1")
            time.sleep(3.5)
        return True
    print(f"[Open] 未找到「{app_name}」且无已知包名映射，请手动打开目标 App。")
    return False


class SocialStop(Exception):
    pass


# One session per caller. A final stop utterance can arrive from another thread.
_SESSION = ContextVar("social_session", default=None)


def _dispatch_action(fn, *args, count=True, **kwargs):
    # Linearize cancellation and bridge dispatch, never lock during inference/sleep.
    from contextlib import nullcontext
    context = _SESSION.get()
    with getattr(context[0], "lock", nullcontext()) if context else nullcontext():
        _before_action(count)
        return fn(*args, **kwargs)


def _before_action(count=True):
    context = _SESSION.get()
    if context is not None:
        cancelled, report = context
        if cancelled():
            raise SocialStop("cancelled")
        if count:
            report["actions"] += 1


def _social_read(pkg):
    nodes = parse(_dump_tree(ui_backend="a11y") or "")
    if not nodes or not _same_app(nodes, pkg):
        raise SocialStop("unreadable_or_changed")
    return nodes


def _topic_evidence(texts, topic):
    terms = re.split(r"[/、或]", topic)
    if judge_content_keywords(texts, terms)[0]:
        return True
    if "端侧大模型" in terms and any(
        "端侧" in text and re.search("推理|部署|大模型|LLM", text, re.I) for text in texts
    ):
        return True
    if "端侧视觉模型" in terms and any(
        "端侧" in text and re.search("视觉|VLM|多模态", text, re.I) for text in texts
    ):
        return True
    return False


def _social_fields(text):
    # Same two fields and 80-character line budget as B03. Omit account identifiers.
    return [("正文与标签: " + " ".join(text.split()))[:80], "作者: @匿名"]


def _relevance(text, topic, url, row):
    if not text:
        return False
    if not topic:
        return True
    fields = _social_fields(text)
    visible = fields[0].removeprefix("正文与标签: ") if url else text
    keyword = _topic_evidence([visible], topic)
    row["keyword"] = keyword
    if not url:
        return keyword
    try:
        yes, _, ms = judge_content_llm(fields, topic, url)
    except (OSError, ValueError, KeyError, IndexError, TypeError, HTTPException):
        raise SocialStop("model_unavailable")
    row.update(model=yes, model_ms=ms)
    # An instruction-tuned router is not authority to save unrelated content.
    return yes and keyword


def _social_item(adapter, nodes, w, h):
    # The Douyin top navigation advertises other live streams on ordinary clips.
    if adapter.paradigm == "feed":
        nodes = [n for n in nodes if n.bounds[3] > h * .12]
    item = adapter.parse_feed_item(nodes, w, h)
    if adapter.name == "douyin":
        # Exclude suggested searches, author badges and the comment input.
        descriptions = [n.attr.get("text") or n.attr.get("content-desc") for n in nodes
                        if n.area and n.attr.get("resource-id", "").endswith(":id/desc")]
        if len(descriptions) == 1 and descriptions[0]:
            item.caption = descriptions[0]
    return item


def _assess(task, nodes, pkg, w, h, url, row, *, verify_existing=False):
    adapter = get_adapter(pkg)
    item = _social_item(adapter, nodes, w, h)
    caption_brief = " ".join((item.title, item.caption)).strip()
    if caption_brief:
        row["caption"] = " ".join(caption_brief.split())[:80]
    if item.is_live or item.is_ad:
        return "skip_live" if item.is_live else "skip_ad"
    if not adapter.is_detail_page(nodes, w, h):
        raise SocialStop("not_detail")
    text = caption_brief
    if not text:
        return "skip_no_caption"
    if not _relevance(text, task.topic, url, row):
        return "skip_relevance"
    if not task.save:
        return "view"
    button = find_save_button(nodes, w, h)
    if not button.node or button.candidate_count != 1:
        return "ambiguous_control"
    if pkg == APP_PACKAGE_MAP["小红书"] and button.node.bounds[1] < h * .82:
        return "outside_detail_bar"
    if verify_existing:
        state = save_state(button.node)
        row["favorite_state"] = state
        return "already_saved" if state == "saved" else "read_only"
    return save_current_item(item, pkg, button, w, h, False, ui_backend="a11y", evidence=row)


def _inline_prompt(nodes, w, h):
    edits = [n for n in nodes if n.area and n.attr.get("class", "").endswith("EditText")]
    if len(edits) != 1 or not _player_controls(nodes, w, h):
        return False
    box = edits[0]
    return (not box.flag("focused") and box.bounds[1] >= h * .75 and box.bounds[2] < w * .75
            and _comment_panel([n for n in nodes if n is not box], w, h) == "none"
            and any("关闭" in n.labels() and n.actionable and n.bounds[0] >= box.bounds[2]
                    and abs(n.center[1] - box.center[1]) < h * .03 for n in nodes))


def _card_matches(card, topic):
    # XHS sometimes exposes a short badge before the actual title.
    texts = [card.title, *card.node.labels()]
    if any(re.search("广告|直播间|直播中|赞助|立即下载", t) for t in texts):
        return False
    return _topic_evidence(texts, topic)


def _social_cards(adapter, nodes, w, h):
    cards = adapter.extract_grid_cards(nodes, w, h)
    if adapter.name != "xiaohongshu":
        return cards
    # The bottom row may be clipped after its title. Only include a full,
    # readable title within a clickable card, never a cover or action overlay.
    for n in nodes:
        x1, y1, x2, y2 = n.bounds
        if not (n.flag("clickable") and y2 == h and y1 > h * .4 and y2 - y1 >= h * .24
                and w * .30 <= x2 - x1 <= w * .56 and n.bounds not in [c.bounds for c in cards]):
            continue
        labels = n.labels()
        if re.search("广告|赞助|直播|立即下载|去看看|立即打开", " ".join(labels)):
            continue
        title = max(labels, key=len, default="")
        if len(title) >= 12:
            cards.append(GridCard(len(cards), title, "", n.center, n.bounds, n))
    return cards


_SAFE_OUTCOMES = {"read_only", "view", "saved", "already_saved", "skip_ad", "skip_live",
                  "skip_relevance", "skip_overlay", "skip_no_caption"}


def _social_loop(task, pkg, w, h, url, report, cancelled):
    adapter = get_adapter(pkg)
    seen = set()
    for index in range(task.limit):
        if cancelled():
            raise SocialStop("cancelled")
        start = time.perf_counter()
        row = {"index": index + 1}
        report["items"].append(row)
        try:
            nodes = _social_read(pkg)
            if adapter.paradigm == "grid":
                cards = _social_cards(adapter, nodes, w, h)
                row["cards"] = len(cards)
                if not cards:
                    raise SocialStop("grid_not_found")
                if not task.detail:
                    row["outcome"] = "view_grid"
                    if index + 1 < task.limit:
                        ok, reason = _advance_page(nodes, pkg, w, h, ui_backend="a11y")
                        if not ok:
                            raise SocialStop(reason)
                        time.sleep(.9)
                    continue
                card = next((c for c in cards if c.title not in seen and
                             _card_matches(c, task.topic)), None)
                if not card:
                    raise SocialStop("no_matching_card")
                seen.add(card.title)
                if guard({"action": "click", "reversible": True}, card.node, pkg, allowed_pkgs={pkg}) != "allow":
                    raise SocialStop("guard_card")
                ok, reason = _click_node(card.node, nodes, pkg, w, h, ui_backend="a11y")
                if not ok:
                    raise SocialStop(reason)
                time.sleep(1.4)
                nodes = _social_read(pkg)
                if not adapter.is_detail_page(nodes, w, h):
                    raise SocialStop("not_detail")
                row["detail"] = True
                try:
                    row["outcome"] = _assess(task, nodes, pkg, w, h, url, row, verify_existing=report["verify_existing"])
                except SocialStop as exc:
                    if str(exc) != "model_unavailable":
                        raise
                    row["outcome"] = "model_unavailable"
                if not adapter.is_detail_page(_social_read(pkg), w, h):
                    raise SocialStop("detail_changed")
                if not _navigate_back(pkg, ui_backend="a11y"):
                    raise SocialStop("back_unconfirmed")
                time.sleep(.9)
                returned = _social_read(pkg)
                row["returned"] = not adapter.is_detail_page(returned, w, h) and any(
                    c.title == card.title for c in _social_cards(adapter, returned, w, h))
                if not row["returned"]:
                    raise SocialStop("back_unconfirmed")
            else:
                item = _social_item(adapter, nodes, w, h)
                # A compact unfocused prompt beside a close icon overlays some clips.
                # Never touch the prompt or save through it. Only advance the pager.
                panel = _comment_panel(nodes, w, h) != "none"
                if panel and not _inline_prompt(nodes, w, h):
                    raise SocialStop("comment_panel")
                if not (_player_controls(nodes, w, h) or item.is_live or item.is_ad):
                    raise SocialStop("not_feed")
                key = (item.author, item.caption, tuple(item.extra_texts))
                if key in seen:
                    raise SocialStop("same_item")
                seen.add(key)
                brief = " ".join((item.title, item.caption)).strip()
                if brief:
                    row["caption"] = " ".join(brief.split())[:80]
                row["outcome"] = "skip_overlay" if panel else _assess(task, nodes, pkg, w, h, url, row, verify_existing=report["verify_existing"])
                if index + 1 < task.limit and row["outcome"] in _SAFE_OUTCOMES:
                    ok, reason = _advance_page(_social_read(pkg), pkg, w, h, ui_backend="a11y")
                    if not ok:
                        raise SocialStop(reason)
                    time.sleep(1)
            if row["outcome"] in _SAFE_OUTCOMES and hasattr(cancelled, "progress"):
                cancelled.progress(cancelled.offset + index + 1)
            if row["outcome"] not in _SAFE_OUTCOMES:
                raise SocialStop(row["outcome"])
        finally:
            row["ms"] = round((time.perf_counter() - start) * 1000)


def run_social(task, width, height, *, model_url=None, cancelled=lambda: False, verify_existing=False):
    """Live only. The Hybrid caller supplies a parsed plan, never model-generated actions."""
    report = dict(actions=0, verified=[], items=[], status="need_human", verify_existing=verify_existing)
    if (task.app not in ("抖音", "小红书", "B站") or task.action not in ("browse", "search")
            or not 1 <= task.limit <= 10 or ((task.save or task.action == "search") and not task.topic)
            or (task.topic and not re.fullmatch(r"[一-鿿a-zA-Z0-9+#./、-]{1,48}", task.topic))
            or (model_url and not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", model_url))):
        return dict(report, status="reject", reason="invalid_social_plan")
    pkg = APP_PACKAGE_MAP[task.app]
    start = time.perf_counter()
    token = _SESSION.set((cancelled, report))
    try:
        if cancelled():
            raise SocialStop("cancelled")
        if task.save and not model_url:
            raise SocialStop("social_model_required")
        if model_url and not health(model_url)[0]:
            raise SocialStop("model_unavailable")
        nodes = parse(_dump_tree(ui_backend="a11y") or "")
        launched = False
        if not _same_app(nodes, pkg):
            if not _same_app(nodes, "com.miui.home"):
                raise SocialStop("start_from_home")
            launcher = ("-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER")
            resolved = adb("shell", "cmd", "package", "resolve-activity", "--brief",
                           *launcher, "-p", pkg).decode().splitlines()
            if not resolved or not re.fullmatch(re.escape(pkg) + r"/[A-Za-z0-9_.]+", resolved[-1]):
                raise SocialStop("launcher_missing")
            _dispatch_action(adb, "shell", "am", "start", "-W", *launcher, "-n", resolved[-1], timeout=12)
            time.sleep(2)
            launched = True
        if pkg == APP_PACKAGE_MAP["抖音"] and (launched or _find_douyin_popup_dismiss(nodes, width, height) is not None):
            current = _prepare_douyin_ready(pkg, width, height, ui_backend="a11y")
        else:
            current = _social_read(pkg)
        report["verified"].append("app")
        if (task.action == "search" and pkg == APP_PACKAGE_MAP["小红书"] and task.detail
                and any(n.attr.get("text") == task.topic and n.bounds[1] < height * .11
                        and n.flag("clickable") and "EditText" not in n.attr.get("class", "") for n in current)
                and _social_cards(get_adapter(pkg), current, width, height)):
            report["verified"].append("matching_search_results")
        elif task.action == "search":
            ok, reason = perform_search(
                task.topic, pkg, width, height, ui_backend="a11y",
                enter_video=bool(task.detail and pkg == APP_PACKAGE_MAP["抖音"]),
            )
            if not ok:
                raise SocialStop(reason)
            _social_read(pkg)
            report["verified"].append("search_submitted")
            if reason.endswith(":enter_video"):
                report["verified"].append("entered_video_feed")
        if task.action == "search" and not task.detail:
            report.update(status="ok", reason="search_submitted")
        else:
            _social_loop(task, pkg, width, height, model_url, report, cancelled)
            if verify_existing and task.save:
                observed = [r["favorite_state"] for r in report["items"] if "favorite_state" in r]
                if "saved" in observed:
                    report["verified"].append("already_saved")
                if observed and "unknown" not in observed:
                    report.update(status="ok", reason="favorite_state_read")
                else:
                    report.update(status="partial", reason="no_verified_state")
            elif task.save and not any(r.get("outcome") in ("saved", "already_saved") for r in report["items"]):
                report.update(status="partial", reason="no_verified_save")
            else:
                report.update(status="ok", reason="limit_reached")
        if cancelled():
            raise SocialStop("cancelled")
    except SocialStop as exc:
        report["reason"] = str(exc)
        if str(exc) == "cancelled":
            report["status"] = "cancelled"
    except (OSError, subprocess.SubprocessError):
        report["reason"] = "transport_error"
    finally:
        if any(row.get("outcome") == "saved" for row in report["items"]):
            report["verified"].append("saved")
        _SESSION.reset(token)
        report["ms"] = round((time.perf_counter() - start) * 1000)
        if report["items"]:
            report["summary"] = {
                "app": task.app,
                "action": task.action,
                "topic": task.topic,
                "viewed": len(report["items"]),
                "saved": sum(1 for r in report["items"] if r.get("outcome") == "saved"),
                "already_saved": sum(1 for r in report["items"] if r.get("outcome") == "already_saved"),
                "skipped": sum(1 for r in report["items"] if str(r.get("outcome", "")).startswith("skip_")),
                "total_ms": report["ms"],
                "items": [
                    {
                        "index": r.get("index"),
                        "outcome": r.get("outcome"),
                        "caption": r.get("caption", ""),
                        "model": r.get("model"),
                        "keyword": r.get("keyword"),
                        "ms": r.get("ms"),
                    }
                    for r in report["items"]
                ],
            }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="PocketGUI-VLM Multi-Step Social Media Agent (T6 + T7)")
    p.add_argument("--app", default="", choices=APP_PACKAGE_MAP, help="Optional app to open first")
    p.add_argument("--search", default="", help="Optional in-app search query before browsing (ASCII native; Chinese via ADBKeyBoard)")
    p.add_argument("--keywords", default="", help="Comma-separated interest keywords (instant local match)")
    p.add_argument("--topic", default="", help="Natural language interest topic (used with --use-llm)")
    p.add_argument("--use-llm", action="store_true", help="Use persistent llama-server for pure-text L2 judgment")
    p.add_argument("--enable-vision", action="store_true", help="Propose L3 coordinates; automatic saves require a matching UI control")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--max-videos", type=int, default=5, help="Maximum videos/posts to inspect")
    p.add_argument("--min-dwell", type=float, default=1.5, help="Min human-like dwell seconds per video")
    p.add_argument("--max-dwell", type=float, default=3.5, help="Max human-like dwell seconds per video")
    p.add_argument("--dry-run", action="store_true", help="Inspect & log decisions without tapping or swiping")
    p.add_argument("--list-only", action="store_true", help="Curate matching items into candidate list without clicking save")
    p.add_argument("--allow-ambiguous-save", action="store_true", help="Allow ambiguous controls outside Douyin; success still requires explicit saved state")
    p.add_argument(
        "--ui-backend",
        choices=("uiautomator", "a11y"),
        default=configured_ui_backend(),
        help="UI tree & native action backend (default from POCKETGUI_UI_BACKEND or uiautomator)",
    )
    p.add_argument("--log", default="", help="Optional JSONL log path")
    args = p.parse_args()
    backend = _resolve_backend(args.ui_backend)

    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    if not keywords and args.search.strip() and not (args.use_llm and args.topic):
        keywords = [args.search.strip()]
    if not keywords and not (args.use_llm and args.topic):
        raise SystemExit("请至少提供 --keywords（如 'AI,大模型'）、--search 或 --use-llm --topic '...'。")

    if args.use_llm or args.enable_vision:
        ok, msg = health(args.base_url)
        if not ok:
            raise SystemExit(f"llama-server 未就绪 ({args.base_url}): {msg}\n请先启动常驻服务，或仅用 --keywords 模式。")

    width, height = get_screen_size()
    print(f"已连接设备 | 分辨率={width}x{height} | backend={backend} | dry_run={args.dry_run} | max_videos={args.max_videos}")

    if args.app and not open_app_if_requested(args.app, width, height, dry_run=args.dry_run, ui_backend=backend):
        return
    target_pkg = APP_PACKAGE_MAP.get(args.app)

    if args.search.strip():
        cur_pkg = target_pkg or foreground_package(parse(_dump_tree(ui_backend=backend) or ""))
        ok_s, msg_s = perform_search(
            args.search.strip(), cur_pkg, width, height, dry_run=args.dry_run, ui_backend=backend,
        )
        if not ok_s:
            hint = (
                "\n提示：当前设备未安装 ADBKeyBoard，中文搜索需先安装 ADBKeyBoard.apk，或改用英文关键词（如 --search Claude）。"
                if msg_s == "chinese_input_requires_adbkeyboard"
                else ""
            )
            raise SystemExit(f"[Search] 自动搜索失败 ({msg_s})，停止执行。{hint}")
        print(f"[Search] 搜索完成: query={args.search.strip()!r} ({msg_s})")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(args.log) if args.log else (ROOT / "logs" / f"social_agent_{ts}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    llm_select = (
        (lambda prompt, gbnf: chat([{"role": "user", "content": prompt}], grammar=gbnf, max_tokens=16, base_url=args.base_url)[0])
        if args.use_llm
        else None
    )

    def vision_ground(inst: str):
        png = adb("exec-out", "screencap", "-p")
        raw, _, _ = infer_gui(png, inst, base_url=args.base_url)
        parsed = parse_answer(raw)
        return parsed.get("point") if parsed else None

    saved_count = 0
    inspected = 0
    feed_times = []
    seen_feed = set()
    stop_reason = "limit"
    seen_cards: set = set()
    curated: list = []
    with log_path.open("w", encoding="utf-8") as wf:
        for idx in range(1, args.max_videos + 1):
            t_step0 = time.perf_counter()
            nodes, event = _browse_page(target_pkg, width, height, args.dry_run, ui_backend=backend)
            if not nodes:
                stop_reason = event
                wf.write(json.dumps({"step": idx, "package": target_pkg, "action_taken": "stop",
                                     "reason": event, "step_ms": round((time.perf_counter() - t_step0) * 1000, 1)}) + "\n")
                break
            pkg = foreground_package(nodes)
            target_pkg = pkg
            adapter = get_adapter(pkg)

            # Grid paradigm (Xiaohongshu / Bilibili waterfall): scan cards -> selectively tap into matches -> back -> scroll
            if adapter.paradigm == "grid" and not adapter.is_detail_page(nodes, width, height):
                cards = [c for c in adapter.extract_grid_cards(nodes, width, height) if c.title not in seen_cards]
                matched_card = None
                match_reason = "no_card_match"
                llm_ms = 0.0
                for card in cards:
                    seen_cards.add(card.title)
                    inspected += 1
                    card_texts = [card.title] + ([card.author] if card.author else [])
                    ok_kw, r_kw = judge_content_keywords(card_texts, keywords) if keywords else (False, "")
                    if ok_kw:
                        matched_card, match_reason = card, r_kw
                        break
                    if args.use_llm and args.topic:
                        ok_llm, r_llm, ms_llm = judge_content_llm([card.summary()], args.topic, base_url=args.base_url)
                        llm_ms += ms_llm
                        if ok_llm:
                            matched_card, match_reason = card, r_llm
                            break

                action_taken = "grid_scroll"
                save_decision: Optional[Decision] = None
                if matched_card is not None:
                    curated.append({"title": matched_card.title, "author": matched_card.author, "reason": match_reason})
                    if args.dry_run or args.list_only:
                        action_taken = "dry_run_card" if args.dry_run else "curated_list"
                    else:
                        ok_card, card_msg = _click_node(
                            matched_card.node, nodes, pkg, width, height, dry_run=False, ui_backend=backend,
                        )
                        if not ok_card:
                            action_taken = card_msg
                        else:
                            time.sleep(1.8)
                            d_nodes = parse(_dump_tree(ui_backend=backend) or "")
                            if foreground_package(d_nodes) == pkg and adapter.is_detail_page(d_nodes, width, height):
                                d_item = adapter.parse_feed_item(d_nodes, width, height)
                                save_decision = find_save_button(
                                    d_nodes, width, height,
                                    llm_select=llm_select,
                                    vision_ground=vision_ground if args.enable_vision else None,
                                )
                                action_taken = save_current_item(
                                    d_item, pkg, save_decision, width, height, False,
                                    allow_ambiguous_save=args.allow_ambiguous_save,
                                    ui_backend=backend,
                                )
                                if action_taken == "saved":
                                    saved_count += 1
                                _navigate_back(pkg, dry_run=False, ui_backend=backend)
                                time.sleep(1.0)
                            else:
                                action_taken = "detail_not_opened"

                step_ms = round((time.perf_counter() - t_step0) * 1000.0, 1)
                rec = {
                    "step": idx,
                    "mode": "grid",
                    "package": pkg,
                    "visible_new_cards": len(cards),
                    "matched_title": matched_card.title if matched_card else None,
                    "reason": match_reason,
                    "action_taken": action_taken,
                    "route_layer": save_decision.layer if save_decision else None,
                    "llm_ms": llm_ms,
                    "step_ms": step_ms,
                }
                wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                wf.flush()
                print(
                    f"[{idx}/{args.max_videos}] [GRID] pkg={pkg} | new_cards={len(cards)} | "
                    f"match={(matched_card.title[:32] if matched_card else None)!r} ({match_reason}) | "
                    f"act={action_taken} | {step_ms:.0f}ms"
                )
                if idx < args.max_videos and matched_card is None:
                    if not args.dry_run:
                        time.sleep(random.uniform(args.min_dwell, args.max_dwell))
                    ok_adv, adv_msg = _advance_page(nodes, pkg, width, height, dry_run=args.dry_run, ui_backend=backend)
                    if not ok_adv:
                        stop_reason = adv_msg
                        break
                    if not args.dry_run:
                        time.sleep(1.0)
                continue

            item = adapter.parse_feed_item(nodes, width, height)
            identity = (item.author, item.title, item.caption)
            duplicate = identity in seen_feed
            if item.title or item.caption:
                seen_feed.add(identity)
            texts = item.searchable_texts()
            inspected += 1
            llm_ms = 0.0
            should_save = False
            reason = ""

            if duplicate and not args.dry_run:
                reason = "skip_duplicate"
            elif item.is_live or item.is_ad:
                reason = "skip_live" if item.is_live else "skip_ad"
            else:
                if keywords and texts:
                    should_save, reason = judge_content_keywords(texts, keywords)
                if texts and not should_save and args.use_llm and args.topic:
                    should_save, reason, llm_ms = judge_content_llm([item.to_prompt_text()], args.topic, base_url=args.base_url)

            action_taken = "skip"
            save_decision = None

            if should_save:
                curated.append({"title": item.title or item.caption[:50], "author": item.author, "reason": reason})
                if args.list_only:
                    action_taken = "curated_list"
                else:
                    save_decision = find_save_button(
                        nodes,
                        width,
                        height,
                        llm_select=llm_select,
                        vision_ground=vision_ground if args.enable_vision else None,
                    )
                    action_taken = save_current_item(
                        item, pkg, save_decision, width, height, args.dry_run,
                        allow_ambiguous_save=args.allow_ambiguous_save,
                        ui_backend=backend,
                    )
                    if action_taken == "saved":
                        saved_count += 1

            step_ms = round((time.perf_counter() - t_step0) * 1000.0, 1)
            rec = {
                "step": idx,
                "package": pkg,
                "should_save": should_save,
                "reason": reason,
                "action_taken": action_taken,
                "route_layer": save_decision.layer if save_decision else None,
                "save_point": list(save_decision.point) if (save_decision and save_decision.point) else None,
                "llm_ms": llm_ms,
                "step_ms": step_ms,
                "content_fields": len(texts),
                "recovery": event or None,
                "distinct_items": len(seen_feed),
            }
            preview = " | ".join(texts[:4])[:70]
            print(
                f"[{idx}/{args.max_videos}] pkg={pkg} | save={should_save} ({reason}) | "
                f"act={action_taken} | layer={rec['route_layer']} | {step_ms:.0f}ms | {preview}"
            )
            if action_taken in {"stale_target", "save_unconfirmed"} or action_taken.startswith("guard_"):
                stop_reason = action_taken
            elif idx < args.max_videos and not args.dry_run:
                time.sleep(random.uniform(args.min_dwell, args.max_dwell))
                fresh, event = _browse_page(target_pkg, width, height, False, ui_backend=backend)
                if not fresh:
                    stop_reason = event
                else:
                    rec["recovery"] = event or rec["recovery"]
                    try:
                        ok_adv, adv_msg = _advance_page(fresh, pkg, width, height, dry_run=False, ui_backend=backend)
                        if not ok_adv:
                            stop_reason = adv_msg
                    except (OSError, subprocess.SubprocessError):
                        stop_reason = "swipe_unconfirmed"
                    time.sleep(0.9)
            rec["elapsed_ms"] = round((time.perf_counter() - t_step0) * 1000, 1)
            feed_times.append(rec["elapsed_ms"])
            if stop_reason != "limit" or idx == args.max_videos:
                rec["stop_reason"] = stop_reason
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            wf.flush()
            if stop_reason != "limit":
                break

    if feed_times:
        p90 = sorted(feed_times)[math.ceil(len(feed_times) * 0.9) - 1]
        print(f"Feed elapsed n={len(feed_times)} distinct={len(seen_feed)} "
              f"P50={statistics.median(feed_times):.1f}ms P90={p90:.1f}ms")
    print(f"结束原因={stop_reason}")
    print(f"\n共检查 {inspected} 次，命中候选 {len(curated)} 条，已验证收藏 {saved_count} 条 | 日志: {log_path}")
    if curated:
        print("候选清单:")
        for i, c in enumerate(curated, 1):
            auth = f" @{c['author']}" if c.get("author") else ""
            print(f"  {i}. {c['title'][:60]}{auth} ({c['reason']})")


if __name__ == "__main__":
    main()
