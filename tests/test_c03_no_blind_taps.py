"""C03 regression tests: ensure zero blind taps when UI tree reads fail or cards are missing."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import social_agent
from app_adapters import ContentItem
from router import Decision
from ui_tree import Node


class TestC03NoBlindTaps(unittest.TestCase):
    def test_dump_xml_safe_never_taps_on_failure(self):
        with patch.object(social_agent, "dump_xml", return_value=None) as mock_dump, \
             patch.object(social_agent, "tap_point") as mock_tap:
            out = social_agent.dump_xml_safe("com.ss.android.ugc.aweme", 1080, 2400, dry_run=False)
            self.assertIsNone(out)
            mock_tap.assert_not_called()
            mock_dump.assert_called_once()

    def test_save_current_item_never_taps_when_observe_fails(self):
        btn = Node(
            attr={
                "package": "com.ss.android.ugc.aweme",
                "enabled": "true",
                "clickable": "true",
                "content-desc": "未选中，收藏12，按钮",
            },
            bounds=(920, 1600, 1050, 1720),
        )
        item = ContentItem(app_mode="feed", author="tester", caption="端侧大模型")
        dec = Decision("tree_rule", btn.center, btn, candidate_count=1)
        with patch.object(social_agent, "dump_xml", return_value=None), \
             patch.object(social_agent, "tap_point") as mock_tap:
            res = social_agent.save_current_item(
                item, "com.ss.android.ugc.aweme", dec, 1080, 2400, dry_run=False
            )
            self.assertEqual(res, "stale_target")
            mock_tap.assert_not_called()

    def test_perform_search_douyin_unreadable_results_never_blind_taps(self):
        search_xml = """<hierarchy rotation="0">
          <node package="com.ss.android.ugc.aweme" class="android.widget.EditText"
                enabled="true" clickable="true" focused="true" text="" content-desc=""
                bounds="[120,130][770,240]"/>
        </hierarchy>"""
        # 1st dump: search input page; 2nd dump: submit button check; 3rd dump: results unreadable (None)
        with patch.object(social_agent, "dump_xml", side_effect=[search_xml, search_xml, None]), \
             patch.object(social_agent, "input_search_text", return_value=(True, "adb_keyboard_b64")), \
             patch.object(social_agent, "adb", return_value=b""), \
             patch.object(social_agent, "tap_point") as mock_tap, \
             patch.object(social_agent.time, "sleep"):
            ok, msg = social_agent.perform_search(
                "端侧大模型", "com.ss.android.ugc.aweme", 1080, 2400, dry_run=False
            )
            self.assertFalse(ok)
            self.assertEqual(msg, "search_results_unreadable")
            mock_tap.assert_not_called()

    def test_perform_search_douyin_no_grid_card_never_blind_taps(self):
        search_xml = """<hierarchy rotation="0">
          <node package="com.ss.android.ugc.aweme" class="android.widget.EditText"
                enabled="true" clickable="true" focused="true" text="" content-desc=""
                bounds="[120,130][770,240]"/>
        </hierarchy>"""
        empty_results_xml = """<hierarchy rotation="0">
          <node package="com.ss.android.ugc.aweme" class="android.widget.TextView"
                enabled="true" clickable="false" text="暂无内容" content-desc=""
                bounds="[400,600][680,680]"/>
        </hierarchy>"""
        with patch.object(social_agent, "dump_xml", side_effect=[search_xml, search_xml, empty_results_xml]), \
             patch.object(social_agent, "input_search_text", return_value=(True, "adb_keyboard_b64")), \
             patch.object(social_agent, "adb", return_value=b""), \
             patch.object(social_agent, "tap_point") as mock_tap, \
             patch.object(social_agent.time, "sleep"):
            ok, msg = social_agent.perform_search(
                "不存在的词", "com.ss.android.ugc.aweme", 1080, 2400, dry_run=False
            )
            self.assertFalse(ok)
            self.assertEqual(msg, "search_card_not_found")
            mock_tap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
