"""Unit and regression tests for M3: scroll exploration (R04), idempotent nav retry (R05), back recovery, and ADBKeyBoard input."""

import base64
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import demo_auto_tap
from task_agent import SETTINGS, run_task, settings_task
from ui_tree import parse


def _n(pkg, text="", b=(0, 0, 400, 80), click=False, extra=""):
    c = 'clickable="true"' if click else 'clickable="false"'
    return f'<node package="{pkg}" enabled="true" {c} text="{text}" {extra} bounds="[{b[0]},{b[1]}][{b[2]},{b[3]}]"/>'


def _tree(*xs):
    return parse("<hierarchy>" + "".join(xs) + "</hierarchy>")


class TestM3NavigationAndInput(unittest.TestCase):
    def test_R04_scroll_explains_when_no_callback_and_recovers_when_wired(self):
        list_page = _tree(
            _n(SETTINGS, "设置"),
            _n(SETTINGS, "WLAN", (0, 100, 400, 180), True),
            _n(SETTINGS, "", (0, 80, 1080, 2400), False, extra='scrollable="true"'),
        )
        # Without scroll callback: records scroll event in trace and stops safely
        r_no_cb = run_task(settings_task("查看系统版本"), lambda: list_page, Mock(), 1080, 2400, poll_interval=0, dry_run=False)
        self.assertTrue(any(t.get("event") == "scroll" for t in r_no_cb.trace))
        self.assertEqual(r_no_cb.reason, "no_safe_route")

        # With scroll callback: scrolls list to reveal '我的设备', then finishes goal
        menu_page = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 100, 400, 180), True))
        version_page = _tree(_n(SETTINGS, "关于手机"), _n(SETTINGS, "Android 版本 14", (0, 700, 400, 780)))
        state = {"page": list_page}
        scrolls = []

        def do_scroll(bounds):
            scrolls.append(bounds)
            state["page"] = menu_page

        def do_tap(x, y):
            state["page"] = version_page

        r_ok = run_task(
            settings_task("查看系统版本"), lambda: state["page"], do_tap, 1080, 2400,
            scroll=do_scroll, poll_interval=0, dry_run=False,
        )
        self.assertEqual(r_ok.status, "ok")
        self.assertEqual(r_ok.value, "Android 版本 14")
        self.assertEqual(scrolls, [(0, 80, 1080, 2400)])

    def test_R05_single_swallowed_tap_recovers_when_nav_retries_enabled(self):
        menu = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 100, 400, 180), True))
        about = _tree(_n(SETTINGS, "关于手机"), _n(SETTINGS, "Android 版本 14", (0, 700, 400, 780)))
        screen, taps = [menu], []

        def tap(x, y):
            taps.append((x, y))
            if len(taps) == 2:
                screen[0] = about

        r = run_task(
            settings_task("查看系统版本"), lambda: screen[0], tap, 1080, 2400,
            poll_interval=0, dry_run=False, max_nav_retries=2,
        )
        self.assertEqual(r.status, "ok", r.reason)
        self.assertEqual(len(taps), 2)

    def test_back_recovery_from_unknown_subpage(self):
        wlan = _tree(_n(SETTINGS, "WLAN"), _n(SETTINGS, "某个网络", (0, 100, 400, 180), True))
        menu = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 100, 400, 180), True))
        version = _tree(_n(SETTINGS, "关于手机"), _n(SETTINGS, "Android 版本 14", (0, 700, 400, 780)))
        state = {"page": wlan}
        backs = []

        def do_back():
            backs.append(1)
            state["page"] = menu

        def do_tap(x, y):
            state["page"] = version

        r = run_task(
            settings_task("查看系统版本"), lambda: state["page"], do_tap, 1080, 2400,
            back=do_back, poll_interval=0, dry_run=False,
        )
        self.assertEqual(r.status, "ok")
        self.assertEqual(len(backs), 1)
        self.assertTrue(any(t.get("event") == "back" for t in r.trace))

    def test_adb_input_text_chinese_uses_adb_keyboard_base64(self):
        with patch("ui_tree.adb") as mock_adb:
            demo_auto_tap.adb_input_text("端侧大模型")
            expected_b64 = base64.b64encode("端侧大模型".encode("utf-8")).decode("ascii")
            mock_adb.assert_called_once_with(
                "shell", "am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", expected_b64, timeout=8
            )


if __name__ == "__main__":
    unittest.main()
