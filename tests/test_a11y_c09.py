"""C09 offline checks: relocate, verify, input split, mock trees. No device, no model."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_identity import RelocateError, relocate, resolve_main_scroll, snapshot_identity
from a11y_runtime import ProgressGuard, execute_back, execute_click, execute_input, execute_scroll
from a11y_sanitize import SCHEMA_VERSION, assert_record_clean, pii_hits, sanitize_record
from a11y_verify import action_verified, classify_tree, page_signature, readback_evidence, state_diff
from tests.test_a11y_bridge import BridgeCase
from tools.a11y_tree_kit import MOCK_SCENARIOS, mock_record, replay, write_mock_jsonl
from ui_tree import parse
import a11y_bridge

PKG = "com.example.app"
W, H = 1080, 2400


def xml(*rows: str) -> str:
    return "<hierarchy>" + "".join(rows) + "</hierarchy>"


def node(**kw) -> str:
    attrs = {
        "package": PKG,
        "class": "android.widget.TextView",
        "text": "",
        "content-desc": "",
        "resource-id": "",
        "enabled": "true",
        "clickable": "false",
        "scrollable": "false",
        "editable": "false",
        "focused": "false",
        "password": "false",
        "bounds": "[0,0][10,10]",
    }
    attrs.update(kw)
    inner = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f"<node {inner}/>"


class TestRelocate(unittest.TestCase):
    def test_stale_bounds_relocate_by_resource_id_and_label(self):
        old = parse(xml(node(
            text="设置", **{"resource-id": "id/settings", "clickable": "true",
                           "bounds": "[40,200][240,400]"},
        )))[0]
        ident = snapshot_identity(old)
        fresh = parse(xml(node(
            text="设置", **{"resource-id": "id/settings", "clickable": "true",
                           "bounds": "[40,260][240,460]"},
        )))
        live = relocate(ident, fresh, expected_pkg=PKG, require_clickable=True)
        self.assertEqual(live.bounds, (40, 260, 240, 460))

    def test_unconfirmed_identity_does_not_use_old_coordinates(self):
        old = parse(xml(node(text="设置", clickable="true", bounds="[40,200][240,400]")))[0]
        ident = snapshot_identity(old)
        fresh = parse(xml(
            node(text="设置", clickable="true", bounds="[40,200][240,400]"),
            node(text="设置", clickable="true", bounds="[300,200][500,400]"),
        ))
        with self.assertRaises(RelocateError) as ctx:
            relocate(ident, fresh, expected_pkg=PKG, require_clickable=True)
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

    def test_blank_identity_cannot_relocate(self):
        old = parse(xml(node(clickable="true", bounds="[40,200][240,400]")))[0]
        with self.assertRaises(RelocateError) as ctx:
            relocate(snapshot_identity(old), parse(xml(node(
                clickable="true", bounds="[40,200][240,400]",
            ))), expected_pkg=PKG)
        self.assertEqual(ctx.exception.reason, "missing_identity")


class TestScrollContainer(unittest.TestCase):
    def test_same_bounds_pagers_without_unique_label_are_rejected(self):
        nodes = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]",
                 **{"class": "androidx.viewpager.widget.ViewPager"}),
            node(scrollable="true", bounds="[0,0][1080,2400]",
                 **{"class": "androidx.viewpager.widget.ViewPager"}),
        ))
        with self.assertRaises(RelocateError) as ctx:
            resolve_main_scroll(nodes, PKG, screen=(W, H))
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

    def test_unique_inner_container_is_selected(self):
        nodes = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(scrollable="true", bounds="[0,120][1080,2200]", **{"content-desc": "视频"}),
        ))
        chosen = resolve_main_scroll(nodes, PKG, screen=(W, H))
        self.assertEqual(chosen.bounds, (0, 120, 1080, 2200))


class TestRuntimeGuards(unittest.TestCase):
    def test_stale_unconfirmed_target_clicks_zero_times(self):
        before = xml(node(text="设置", clickable="true", bounds="[40,200][240,400]"))
        after = xml(
            node(text="设置", clickable="true", bounds="[40,260][240,460]"),
            node(text="设置", clickable="true", bounds="[300,260][500,460]"),
        )
        nodes = parse(before)
        dumps = iter([after, after, after])
        with patch("a11y_bridge.click", return_value={
            "ok": False, "performed": False, "error": "stale_control", "action_id": "stale001",
        }) as click, patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(dumps)):
            row = execute_click(nodes[0], nodes, W, H, expected_pkg=PKG, dump_fn=lambda: after)
        self.assertEqual(click.call_count, 1)
        self.assertFalse(row["verified"])
        self.assertEqual(row["error"], "ambiguous_target")
        self.assertEqual(row["recovery"], "relocate_failed")

    def test_non_idempotent_unknown_result_never_reclicks(self):
        tree = xml(
            node(text="笔记甲", bounds="[40,400][800,520]"),
            node(**{"content-desc": "未选中，收藏25，按钮", "clickable": "true",
                    "bounds": "[900,1600][1080,1760]"}),
        )
        nodes = parse(tree)
        with patch("a11y_bridge.click", return_value={
            "ok": False, "performed": False, "error": "timed out", "action_id": "favlost1",
        }) as click, patch("a11y_bridge.dump_xml", return_value=tree):
            row = execute_click(
                nodes[1], nodes, W, H, expected_pkg=PKG, kind="favorite", expect="favorite",
                dump_fn=lambda: tree,
            )
        click.assert_called_once()
        self.assertFalse(row["verified"])
        self.assertEqual(row["recovery"], "readback_only")
        self.assertFalse(row["retryable"])

    def test_input_does_not_submit(self):
        tree = xml(node(
            **{"class": "android.widget.EditText", "text": "", "clickable": "true",
               "editable": "true", "focused": "true", "bounds": "[80,120][1000,220]",
               "content-desc": "搜索"},
        ))
        nodes = parse(tree)
        typed = xml(node(
            **{"class": "android.widget.EditText", "text": "WLAN", "clickable": "true",
               "editable": "true", "focused": "true", "bounds": "[80,120][1000,220]",
               "content-desc": "搜索"},
        ))
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}) as focus, \
                patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True}) as setter, \
                patch("a11y_bridge.click") as click:
            row = execute_input(
                nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG, dump_fn=lambda: typed,
            )
        focus.assert_called_once()
        setter.assert_called_once()
        click.assert_not_called()
        self.assertTrue(row["verified"])
        self.assertEqual(row["state_diff"]["text_after"], "WLAN")

    def test_ambiguous_scroll_returns_structured_error(self):
        nodes = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(scrollable="true", bounds="[0,0][1080,2400]"),
        ))
        with patch("a11y_bridge.scroll") as scroll:
            row = execute_scroll(nodes, W, H, expected_pkg=PKG)
        scroll.assert_not_called()
        self.assertEqual(row["error"], "ambiguous_target")
        self.assertEqual(row["recovery"], "ambiguous_scroll")

    def test_unique_stale_relocate_reclicks_once_with_new_bounds(self):
        before = xml(node(
            text="设置", clickable="true", bounds="[40,200][240,400]",
            **{"resource-id": "id/settings"},
        ))
        after = xml(node(
            text="设置", clickable="true", bounds="[40,260][240,460]",
            **{"resource-id": "id/settings"},
        ))
        landed = xml(node(text="WLAN", clickable="true", bounds="[40,200][240,400]"))
        nodes = parse(before)
        dumps = iter([after, landed])
        receipts = iter([
            {"ok": False, "performed": False, "error": "stale_control", "action_id": "stale002"},
            {"ok": True, "performed": True, "changed": True, "action_id": "stale003"},
        ])
        with patch("a11y_bridge.click", side_effect=lambda *a, **k: next(receipts)) as click:
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, dump_fn=lambda: next(dumps),
            )
        self.assertEqual(click.call_count, 2)
        self.assertEqual(click.call_args_list[1][0][2], (40, 260, 240, 460))
        self.assertTrue(row["verified"])
        self.assertTrue(row["target"]["relocated"])

    def test_submit_node_is_never_implied_by_input(self):
        tree = xml(node(
            **{"class": "android.widget.EditText", "text": "", "clickable": "true",
               "editable": "true", "focused": "true", "bounds": "[80,120][1000,220]",
               "content-desc": "搜索"},
        ))
        nodes = parse(tree)
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}), \
                patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True}), \
                patch("a11y_bridge.click") as click:
            row = execute_input(
                nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG, dump_fn=lambda: tree,
                submit_node=nodes[0],
            )
        click.assert_not_called()
        self.assertEqual(row["error"], "submit_not_implied")
        self.assertFalse(row["verified"])

    def test_desktop_back_noise_is_not_verified_and_trips_no_progress(self):
        home = xml(
            node(text="时钟", clickable="true", bounds="[40,400][240,600]"),
            node(text="12:01", bounds="[900,40][1040,80]"),
        )
        later = xml(
            node(text="时钟", clickable="true", bounds="[40,400][240,600]"),
            node(text="12:02", bounds="[900,40][1040,80]"),
        )
        nodes = parse(home)
        guard = ProgressGuard(limit=3)
        with patch("a11y_bridge.back", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "back0001",
        }) as back:
            rows = [
                guard.observe(execute_back(nodes, expected_pkg=PKG, dump_fn=lambda: later))
                for _ in range(3)
            ]
        self.assertEqual(back.call_count, 3)
        self.assertTrue(all(not row["verified"] for row in rows))
        self.assertEqual(rows[-1]["recovery"], "no_progress")


class TestVerification(unittest.TestCase):
    def test_noise_does_not_verify_completion(self):
        before = parse(xml(
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(text="点赞 12", bounds="[900,1400][1040,1480]"),
        ))
        after = parse(xml(
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(text="点赞 13", bounds="[900,1400][1040,1480]"),
        ))
        self.assertEqual(page_signature(before), page_signature(after))
        diff = state_diff(before, after, PKG)
        self.assertIn("noise_only", diff["kinds"])
        self.assertFalse(action_verified(diff, expect="page"))

    def test_empty_tree_and_wrong_app_are_not_success(self):
        empty = readback_evidence("<hierarchy></hierarchy>", PKG)
        self.assertEqual(empty["tree_kind"], "empty_tree")
        self.assertFalse(empty["verified_success"])
        wrong = readback_evidence(xml(node(text="浏览器", clickable="true", bounds="[0,0][100,100]")),
                                  "com.android.settings")
        self.assertEqual(classify_tree(parse(xml(node(
            text="浏览器", clickable="true", bounds="[0,0][100,100]",
        ))), "com.android.settings"), "wrong_app")
        self.assertFalse(wrong["verified_success"])

    def test_count_only_favorite_stays_unknown_in_evidence(self):
        evidence = readback_evidence(xml(node(
            text="收藏 93", clickable="true", bounds="[700,2200][900,2360]",
        )), PKG)
        self.assertEqual(evidence["favorite"], {})


class TestSanitizeAndMockTrees(unittest.TestCase):
    def test_flag_alone_is_not_enough(self):
        dirty = {
            "schema_version": SCHEMA_VERSION,
            "sanitized": True,
            "goal": "联系 13800138000",
            "pkg": PKG,
            "history": [],
            "raw_xml": "<hierarchy/>",
        }
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        cleaned = sanitize_record(dirty)
        self.assertEqual(cleaned["goal"], "联系 [phone]")
        self.assertFalse(pii_hits(json.dumps(cleaned, ensure_ascii=False)))

    def test_mock_jsonl_covers_required_scenarios_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mock.jsonl"
            n = write_mock_jsonl(path)
            self.assertEqual(n, len(MOCK_SCENARIOS))
            report = replay(path)
            self.assertEqual(report["count"], n)
            self.assertEqual(report["kinds"]["empty_tree"], "empty_tree")
            self.assertEqual(report["kinds"]["wrong_app"], "wrong_app")
        for name in MOCK_SCENARIOS:
            row = mock_record(name)
            self.assertEqual(row["schema_version"], SCHEMA_VERSION)
            self.assertTrue(row["sanitized"])
            for key in ("episode_id", "template_family", "split_hint", "goal", "pkg",
                        "history", "screen_size", "target_action", "target_label", "target_bounds"):
                self.assertIn(key, row)


class TestBridgeClientCompat(BridgeCase):
    def test_set_text_encodes_payload_and_does_not_send_enter(self):
        fake = self.phone({
            "set_text": [({"ok": True, "performed": True, "changed": True, "action_id": "type0001"}, b"")],
        })
        row = a11y_bridge.set_text(PKG, "搜索", (80, 120, 1000, 220), "WLAN", action_id="type0001")
        self.assertTrue(row["ok"])
        self.assertEqual(len(fake.requests), 1)
        self.assertTrue(fake.requests[0].startswith("set_text "))
        self.assertIn("text=WLAN", fake.requests[0])
        self.assertNotIn("keyevent", fake.requests[0])
        self.assertNotIn("ENTER", fake.requests[0])

    def test_unknown_command_does_not_fall_back_to_adb(self):
        self.phone({
            "set_text": [({"ok": False, "performed": False, "error": "unknown_command",
                           "action_id": "oldapk01"}, b"")],
        })
        with patch("ui_tree.adb") as adb:
            row = a11y_bridge.set_text(PKG, "搜索", (80, 120, 1000, 220), "WLAN", action_id="oldapk01")
        self.assertFalse(row["ok"])
        self.assertEqual(row["error"], "unknown_command")
        adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
