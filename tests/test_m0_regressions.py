"""Permanent CI regression tests for M0 P0 fixes (R01, R07, R08, R09, R10, R11, R12, P-XML)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_step import guard
from app_adapters import get_adapter, save_state
from router import decide
from social_agent import find_save_button, save_current_item
from task_agent import SETTINGS, run_task, settings_task
from ui_tree import parse

XHS = "com.xingin.xhs"


def _n(pkg, text="", b=(0, 0, 400, 80), click=False, inner="", extra=""):
    c = 'clickable="true"' if click else 'clickable="false"'
    return (
        f'<node package="{pkg}" enabled="true" {c} text="{text}" {extra} '
        f'bounds="[{b[0]},{b[1]}][{b[2]},{b[3]}]">{inner}</node>'
    )


def _tree(*xs):
    return parse("<hierarchy>" + "".join(xs) + "</hierarchy>")


class TestM0P0Regressions(unittest.TestCase):
    def test_R01_nested_menu_label_is_not_about_page(self):
        label = _n(SETTINGS, "我的设备", (20, 110, 300, 170))
        wrapper = _n(SETTINGS, b=(10, 105, 390, 175), inner=label)
        home = _tree(_n(SETTINGS, b=(0, 100, 400, 180), click=True, inner=wrapper))
        r = run_task(settings_task("查看手机信息"), lambda: home, Mock(), 1080, 2400, poll_interval=0, dry_run=False)
        self.assertNotEqual(r.status, "ok", r.reason)

    def test_R07_english_destructive_label_needs_confirm(self):
        node = _tree(_n(SETTINGS, "Delete all", click=True))[0]
        self.assertEqual(guard({"action": "click"}, node, SETTINGS), "confirm")

    def test_R08_generic_ok_in_destructive_dialog_needs_confirm(self):
        nodes = _tree(_n(SETTINGS, "将删除全部数据"), _n(SETTINGS, "确定", (0, 100, 400, 180), True))
        self.assertEqual(guard({"action": "click"}, nodes[1], SETTINGS), "confirm")

    def test_R09_no_vlm_call_when_no_save_control_exists(self):
        page = _tree(_n(XHS, "正文", (0, 500, 900, 600)))
        vlm = Mock(return_value=[900, 900])
        dec = find_save_button(page, 1080, 2400, vision_ground=vlm)
        self.assertEqual(dec.layer, "fail")
        vlm.assert_not_called()

    def test_R10_unknown_toggle_state_is_not_toggled(self):
        xml = (
            _n(XHS, "作者甲", (100, 120, 500, 200))
            + _n(XHS, "端侧大模型实测", (0, 900, 900, 1000))
            + _n(XHS, "收藏 128", (600, 2200, 800, 2300), True)
        )
        nodes = _tree(xml)
        item = get_adapter(XHS).parse_feed_item(nodes, 1080, 2400)
        dec = find_save_button(nodes, 1080, 2400)
        self.assertEqual(save_state(dec.node), "unknown")
        with patch("social_agent.dump_xml", return_value="<hierarchy>" + xml + "</hierarchy>"), \
             patch("social_agent.tap_point") as tap, patch("social_agent.time.sleep"):
            res = save_current_item(item, XHS, dec, 1080, 2400, False)
        self.assertEqual(res, "save_state_unknown")
        tap.assert_not_called()

    def test_R11_vision_timeout_degrades_not_crashes(self):
        def boom(_):
            raise TimeoutError("simulated timeout")

        self.assertEqual(decide("点击图标", None, [], 1080, 2400, vision_ground=boom).layer, "fail")

    def test_R12_foreign_overlay_blocks_action(self):
        page = _tree(
            _n(SETTINGS, "设置"),
            _n(SETTINGS, "我的设备", (0, 100, 400, 180), True),
            _n("com.lbe.security.miui", "是否允许", (0, 90, 1080, 2400)),
        )
        tap = Mock()
        r = run_task(settings_task("查看系统版本"), lambda: page, tap, 1080, 2400, poll_interval=0, dry_run=False)
        self.assertEqual(r.reason, "unexpected_package")
        tap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
