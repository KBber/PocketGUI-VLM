"""Unit and regression tests for M1: ui_model.py Element layer + R02, R03, R06 fixes."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from router import decide
from task_agent import SETTINGS, _settings_state, run_task, settings_task
from ui_model import build, compact_elements, interactive_fingerprint, rank_elements, score_element, static_texts
from ui_tree import parse


def _n(pkg, text="", b=(0, 0, 400, 80), click=False, inner="", extra=""):
    c = 'clickable="true"' if click else 'clickable="false"'
    return (
        f'<node package="{pkg}" enabled="true" {c} text="{text}" {extra} '
        f'bounds="[{b[0]},{b[1]}][{b[2]},{b[3]}]">{inner}</node>'
    )


def _tree(*xs):
    return parse("<hierarchy>" + "".join(xs) + "</hierarchy>")


class TestM1UIModelAndRegressions(unittest.TestCase):
    def test_element_build_key_and_compact(self):
        toggle = _n(SETTINGS, "", (800, 110, 960, 170), click=True, extra='checkable="true" checked="false" resource-id="com.android.settings:id/switch_widget"')
        row = _n(SETTINGS, "深色模式", (0, 100, 1080, 180), click=False, inner=toggle)
        nodes = _tree(row)
        elems = build(nodes, 1080, 2400)
        self.assertEqual(len(elems), 1)
        e = elems[0]
        self.assertEqual(e.role, "toggle")
        self.assertEqual(e.row, "深色模式")
        self.assertIs(e.state, False)
        self.assertEqual(score_element(e, ["深色模式"]), 0.9)
        self.assertIn("row=", compact_elements(elems))
        self.assertIn(" off", compact_elements(elems))

    def test_interactive_fingerprint_ignores_ticking_static_text(self):
        f1 = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 100, 400, 180), True), _n(SETTINGS, "下载中 1%", (0, 700, 400, 780)))
        f2 = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 100, 400, 180), True), _n(SETTINGS, "下载中 99%", (0, 700, 400, 780)))
        f3 = _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 200, 400, 280), True), _n(SETTINGS, "下载中 99%", (0, 700, 400, 780)))
        self.assertEqual(interactive_fingerprint(f1, 1080, 2400), interactive_fingerprint(f2, 1080, 2400))
        self.assertNotEqual(interactive_fingerprint(f2, 1080, 2400), interactive_fingerprint(f3, 1080, 2400))

    def test_R02_unrelated_subpage_is_unknown(self):
        page = _tree(_n(SETTINGS, "WLAN"), _n(SETTINGS, "某个网络", (0, 100, 400, 180), True))
        self.assertEqual(_settings_state(page).page, "unknown")

    def test_R03_ticking_text_does_not_block_stable_target(self):
        frames = [
            _tree(_n(SETTINGS, "设置"), _n(SETTINGS, "我的设备", (0, 100, 400, 180), True), _n(SETTINGS, f"下载中 {i}%", (0, 700, 400, 780)))
            for i in range(60)
        ]
        it, last, tap = iter(frames), [[]], Mock()

        def read():
            last[0] = next(it, last[0])
            return last[0]

        r = run_task(settings_task("查看系统版本"), read, tap, 1080, 2400, poll_interval=0, dry_run=False)
        self.assertGreaterEqual(tap.call_count, 1, r.reason)

    def test_R06_substring_must_not_auto_hit_reset(self):
        page = _tree(_n(SETTINGS, "重置所有设置", (0, 100, 400, 180), True))
        dec = decide("打开设置", "设置", page, 1080, 2400)
        self.assertNotEqual(dec.layer, "tree_rule")

    def test_static_texts_excludes_nested_clickable(self):
        inner = _n(SETTINGS, "我的设备", (20, 110, 300, 170))
        wrap = _n(SETTINGS, "", (10, 105, 390, 175), inner=inner)
        row = _n(SETTINGS, "", (0, 100, 400, 180), click=True, inner=wrap)
        header = _n(SETTINGS, "设置", (0, 0, 400, 80))
        texts = [t for _, t in static_texts(_tree(header, row))]
        self.assertEqual(texts, ["设置"])


if __name__ == "__main__":
    unittest.main()
