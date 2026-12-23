"""Offline task replays. All control trees and device responses are synthetic."""

import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demo_auto_tap
from task_agent import HOME, SETTINGS, run_task, settings_task
from ui_tree import parse


def screen(pkg, title, *buttons, version=""):
    children = [f'<node package="{pkg}" text="{title}" bounds="[0,0][400,80]"/>']
    for i, label in enumerate(buttons, start=1):
        children.append(
            f'<node package="{pkg}" enabled="true" clickable="true" text="{label}" '
            f'bounds="[0,{100*i}][400,{100*i+80}]"/>'
        )
    if version:
        children.append(f'<node package="{pkg}" text="{version}" bounds="[0,700][400,780]"/>')
    return parse("<hierarchy>" + "".join(children) + "</hierarchy>")


LAUNCHER = screen(HOME, "桌面", "设置")
MENU = screen(SETTINGS, "设置", "我的设备")
ABOUT = screen(SETTINGS, "我的设备", "详细信息与规格")
VERSION = screen(SETTINGS, "关于手机", version="Android 版本 14")


class TestTaskAgent(unittest.TestCase):
    def replay(self, frames, goal="查看系统版本", **kwargs):
        frames = iter(frames)
        latest = []

        def read():
            nonlocal latest
            latest = next(frames, latest)
            return latest

        self.tap = Mock(side_effect=kwargs.pop("tap_error", None))
        return run_task(
            settings_task(goal), read, self.tap, 1080, 2400, poll_interval=0,
            dry_run=kwargs.pop("dry_run", False), **kwargs,
        )

    def test_full_path_verifies_each_subgoal(self):
        result = self.replay([LAUNCHER, LAUNCHER, MENU, MENU, ABOUT, ABOUT, VERSION])
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.verified, ["settings", "about", "version"])
        self.assertEqual(result.value, "Android 版本 14")
        self.assertEqual(result.actions, 3)
        plans = [step["path"] for step in result.trace if step["event"] == "plan"]
        # The shortcut predicted from the launcher is missing on the actual settings page.
        self.assertEqual(plans, [["设置", "详细信息与规格"], ["我的设备", "详细信息与规格"], ["详细信息与规格"]])

    def test_reenter_from_intermediate_or_completed_page(self):
        result = self.replay([ABOUT, ABOUT, VERSION])
        self.assertEqual(result.actions, 1)
        result = self.replay([VERSION])
        self.assertEqual(result.status, "ok")
        self.tap.assert_not_called()

    def test_missing_icon_launches_only_settings_and_verifies(self):
        home = screen(HOME, "桌面", "其他设置")
        launch = Mock()
        result = self.replay([home, home, MENU], goal="打开设置", launch=launch)
        self.assertEqual(result.status, "ok")
        launch.assert_called_once_with(SETTINGS)
        self.tap.assert_not_called()
        launch.reset_mock()
        result = self.replay([home], goal="打开设置", launch=launch)
        self.assertEqual(result.status, "need_human")
        launch.assert_called_once_with(SETTINGS)
        self.tap.assert_not_called()

    def test_unexpected_valid_intermediate_page_replans(self):
        result = self.replay([MENU, MENU, LAUNCHER, LAUNCHER, VERSION])
        self.assertEqual(result.status, "ok")
        self.assertIn("replan", [r["event"] for r in result.trace])
        self.assertEqual(result.actions, 2)

    def test_delayed_result_and_transient_observation_failure(self):
        result = self.replay([MENU, MENU, [], MENU, VERSION], max_actions=1)
        self.assertEqual(result.status, "ok")
        self.tap.assert_called_once()

    def test_failed_shortcut_replans_through_about(self):
        page = screen(SETTINGS, "设置", "我的设备", "全部参数")
        result = self.replay([page, page, page, page, page, VERSION])
        self.assertEqual(result.status, "ok")
        self.assertEqual([call.args for call in self.tap.call_args_list], [(200, 240), (200, 140)])
        self.assertIn("no_progress", [r["event"] for r in result.trace])

    def test_no_retry_when_tap_receipt_unknown(self):
        page = screen(SETTINGS, "设置", "我的设备", "全部参数")
        error = subprocess.TimeoutExpired("adb", 5)
        result = self.replay([page], tap_error=error)
        self.assertEqual(result.reason, "dispatch_unknown")
        self.tap.assert_called_once()
        result = self.replay([page, page, VERSION], tap_error=error)
        self.assertEqual(result.status, "ok")
        self.tap.assert_called_once()

    def test_changed_target_is_not_tapped(self):
        result = self.replay([MENU, VERSION])
        self.assertEqual(result.status, "ok")
        self.tap.assert_not_called()

    def test_disabled_or_covered_control_is_not_tapped(self):
        disabled = screen(SETTINGS, "设置", "我的设备")
        disabled[-1].attr["enabled"] = "false"
        result = self.replay([MENU, disabled])
        self.assertEqual(result.status, "need_human")
        self.tap.assert_not_called()
        result = self.replay([MENU, screen("other.pkg", "设置", "我的设备")])
        self.assertEqual(result.reason, "unexpected_package")
        self.tap.assert_not_called()

    def test_foreground_package_alone_only_proves_open_settings(self):
        result = self.replay([MENU], goal="打开设置")
        self.assertEqual(result.status, "ok")
        self.tap.assert_not_called()
        result = self.replay([MENU, MENU, ABOUT], goal="查看手机信息")
        self.assertEqual(result.status, "ok")
        self.tap.assert_called_once()

    def test_stuck_action_does_not_repeat(self):
        result = self.replay([MENU])
        self.assertEqual(result.reason, "no_safe_route")
        self.tap.assert_called_once()

    def test_missing_evidence_and_foreign_app(self):
        for page in (screen(SETTINGS, "关于手机", "存储空间", version="128 GB"),
                     screen(SETTINGS, "设置", "关于手机", version="Android 版本 14"),
                     screen("com.other", "关于手机", version="Android 版本 14"), []):
            with self.subTest(page=page):
                result = self.replay([page], dry_run=True)
                self.assertNotEqual(result.status, "ok")
                self.tap.assert_not_called()

    def test_action_and_time_limits(self):
        result = self.replay([LAUNCHER, LAUNCHER, MENU], max_actions=1)
        self.assertEqual(result.reason, "action_budget")
        self.tap.assert_called_once()
        result = self.replay([LAUNCHER], timeout=0)
        self.assertEqual(result.reason, "timeout")
        self.tap.assert_not_called()

    def test_duplicate_target_requires_selection(self):
        page = screen(SETTINGS, "设置", "我的设备", "我的设备")
        result = self.replay([page], llm_select=lambda p, g: '{"id":-1}')
        self.assertEqual(result.reason, "no_safe_route")
        self.tap.assert_not_called()
        result = self.replay([page, page, VERSION], llm_select=lambda p, g: '{"id":1}')
        self.assertEqual(result.trace[0]["layer"], "tree_select")
        self.tap.assert_called_once_with(200, 240)

    def test_cli_preview_does_not_dispatch(self):
        with patch("sys.argv", ["demo_auto_tap.py", "--goal", "查看系统版本"]), \
                patch("demo_auto_tap.find_adb", return_value="adb"), \
                patch("demo_auto_tap.run_adb", side_effect=["phone\tdevice", "1080x2400"]), \
                patch("ui_tree.dump_xml", return_value="mock"), patch("ui_tree.parse", return_value=MENU), \
                patch("ui_tree.adb") as adb, patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(demo_auto_tap.main(), 0)
            self.assertEqual(json.loads(output.getvalue())["status"], "dry_run")
            adb.assert_not_called()
