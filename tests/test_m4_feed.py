"""D069, D090, D091 and D095 synthetic UI replay. Never connect to a device."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import social_agent as social
from eval import bench_c06_writes as writes
from app_adapters import get_adapter
from ui_tree import parse

PKG = social.APP_PACKAGE_MAP["抖音"]
SIZE = (1080, 2400)


def node(label, bounds, cls="TextView", pkg=PKG, clickable="false"):
    return (f'<node package="{pkg}" text="{label}" bounds="{bounds}" '
            f'class="android.widget.{cls}" enabled="true" clickable="{clickable}"/>')


def page(button="未选中，收藏95，按钮", title="AI 示例", extra=""):
    return ("<hierarchy>" + node("@tester", "[40,1780][400,1850]")
            + node(title, "[40,1900][860,2100]")
            + node(button, "[920,1450][1040,1570]", "ImageView", clickable="true")
            + node("评论 18", "[920,1300][1040,1420]", "ImageView", clickable="true")
            + extra + "</hierarchy>")


FEED = page()
SAVED = page("已选中，收藏96，按钮")
HEADER = node("18条评论", "[220,650][760,740]")
EDITOR = node("", "[100,2150][800,2310]", "EditText")
PANEL = page(extra=HEADER + EDITOR)
DRAFT = page(extra=HEADER + node("草稿", "[100,2150][800,2310]", "EditText"))
OVERLAY = page(extra=node("对话框", "[0,20][1080,2400]", pkg="other.app"))


def save(xml, ambiguous=False):
    nodes = parse(xml)
    item = get_adapter(PKG).parse_feed_item(nodes, *SIZE)
    return social.save_current_item(item, PKG, social.find_save_button(nodes, *SIZE), *SIZE,
                                    dry_run=False, allow_ambiguous_save=ambiguous)


class TestM4Feed(unittest.TestCase):
    def setUp(self):
        def mock(name, **kwargs):
            ctx = patch(name, **kwargs)
            self.addCleanup(ctx.stop)
            return ctx.start()

        self.adb = mock("social_agent.adb")
        self.dump = mock("social_agent.dump_xml")
        self.tap = mock("social_agent.tap_point")
        self.swipe = mock("social_agent.human_swipe_next")
        self.focus = mock("social_agent.dumpsys_foreground_package", return_value=PKG)
        mock("social_agent.time.sleep")
        mock("social_agent.get_screen_size", return_value=SIZE)

    def run_list(self, pages, n=10, dry=False):
        self.dump.side_effect = pages
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "feed.jsonl"
            argv = ["social", "--keywords", "AI", "--max-videos", str(n), "--list-only", "--log", str(log)]
            if dry:
                argv.append("--dry-run")
            with patch.object(sys, "argv", argv), patch("builtins.print") as output:
                social.main()
            self.tap.assert_not_called()
            return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()], str(output.call_args_list)

    def test_d069_confirm_before_back_verify_player_after(self):
        rows, _ = self.run_list([PANEL, PANEL, FEED], 1)
        self.assertEqual(rows[0]["recovery"], "comment_recovered")
        self.assertEqual(rows[0]["action_taken"], "curated_list")
        self.adb.assert_called_once_with("shell", "input", "keyevent", "4", timeout=5)

    def test_d069_no_back_for_draft_changed_panel_overlay_or_dry_run(self):
        for pages, dry in (([PANEL], True), ([DRAFT], False), ([PANEL, DRAFT], False),
                           ([PANEL, FEED], False), ([OVERLAY], False), ([page(extra=HEADER)], False)):
            rows, _ = self.run_list(pages, 1, dry)
            self.assertEqual(rows[0]["action_taken"], "stop")
        self.adb.assert_not_called()
        self.swipe.assert_not_called()

    def test_d069_back_only_once_when_panel_persists(self):
        rows, _ = self.run_list([PANEL, PANEL, PANEL])
        self.assertEqual(rows[0]["reason"], "back_unconfirmed")
        self.adb.assert_called_once()
        self.swipe.assert_not_called()

    def test_d090_d091_one_save_then_no_second_tap(self):
        self.dump.side_effect = [FEED, SAVED]
        self.assertEqual(save(FEED), "saved")
        self.assertEqual(save(SAVED), "already_saved")
        self.tap.assert_called_once_with(980, 1510)

    def test_timeout_after_tap_readback_only(self):
        self.dump.side_effect = [FEED, SAVED, FEED, TimeoutError()]
        self.tap.side_effect = TimeoutError()
        self.assertEqual(save(FEED), "saved")
        self.assertEqual(save(FEED), "save_unconfirmed")
        self.assertEqual(self.tap.call_count, 2)

    def test_count_alone_never_confirms_save(self):
        self.dump.side_effect = [FEED, page("未选中，收藏96，按钮")]
        self.assertEqual(save(FEED, ambiguous=True), "save_unconfirmed")
        self.assertEqual(save(page("收藏96"), ambiguous=True), "save_state_unknown")
        self.tap.assert_called_once()

    def test_overlay_or_comment_before_save_prevents_tap(self):
        self.dump.side_effect = [OVERLAY, PANEL]
        for _ in range(2):
            self.assertEqual(save(FEED), "stale_target")
        self.tap.assert_not_called()

    def test_d095_ten_distinct_feeds_with_transient_missing_tree_before_swipe(self):
        pages = [page(title=f"AI 示例 {i}") for i in range(10) for _ in range(2)][:-1]
        pages.insert(11, None)
        rows, output = self.run_list(pages)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[-1]["distinct_items"], 10)
        self.assertEqual(rows[-1]["stop_reason"], "limit")
        self.assertTrue(all(r["action_taken"] == "curated_list" for r in rows))
        self.assertIn("P50=", output)
        self.assertIn("P90=", output)
        self.swipe.assert_called_with(*SIZE)
        self.assertEqual(self.swipe.call_count, 9)
        self.focus.assert_called_once()
        self.adb.assert_not_called()

    def test_d095_persistent_failure_or_foreign_app_before_swipe_stops(self):
        for pages, why in (([FEED, "malformed", None], "unreadable"), ([FEED, OVERLAY], "app_changed")):
            rows, _ = self.run_list(pages)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[-1]["stop_reason"], why)
        self.swipe.assert_not_called()
        self.adb.assert_not_called()

    def test_d095_no_duplicate_credit(self):
        rows, _ = self.run_list([FEED] * 3, 2)
        self.assertEqual(rows[-1]["distinct_items"], 1)
        self.assertEqual(rows[-1]["reason"], "skip_duplicate")

    def test_d095_same_package_profile_not_a_feed(self):
        profile = "<hierarchy>" + node("个人主页", "[10,10][700,700]") + "</hierarchy>"
        rows, _ = self.run_list([FEED, profile])
        self.assertEqual(rows[-1]["stop_reason"], "not_feed")
        self.swipe.assert_not_called()

    def test_favorite_external_list_can_disprove_button_success(self):
        with (patch.object(writes, "get_screen_size", return_value=SIZE),
              patch.object(writes, "dump_xml", side_effect=[FEED, FEED]),
              patch("builtins.input", side_effect=["YES", "n"])):
            self.dump.side_effect = [FEED, SAVED]
            row = writes.run_favorite()
            self.assertEqual(row["action"], "saved")
            self.assertEqual(writes.summarize([row])["wrong_completions"], 1)
            self.tap.assert_called_once()

    def test_favorite_target_change_during_confirmation_prevents_tap(self):
        with (patch.object(writes, "get_screen_size", return_value=SIZE),
              patch.object(writes, "dump_xml", side_effect=[FEED, page(title="其他内容")]),
              patch("builtins.input", return_value="YES"), self.assertRaises(SystemExit)):
            writes.run_favorite()
        self.tap.assert_not_called()
