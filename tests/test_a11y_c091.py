"""C09.1 audit counterexamples. Offline mock only; no device, no model."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_executor import A11yActionRejected, resolve_click_for_node, resolve_editable_for_node
from a11y_identity import RelocateError, relocate, snapshot_identity
from a11y_runtime import execute_click, execute_input, execute_scroll
from a11y_sanitize import SCHEMA_VERSION, assert_record_clean, sanitize_record
from a11y_verify import action_verified, favorite_transition, readback_evidence, state_diff
from ui_tree import parse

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
        "editable": "false",
        "focused": "false",
        "password": "false",
        "bounds": "[0,0][10,10]",
    }
    attrs.update(kw)
    inner = " ".join(f'{k}="{v}"' for k, v in attrs.items())
    return f"<node {inner}/>"


class TestIdentityRebound(unittest.TestCase):
    def test_same_rid_favorite_to_follow_does_not_reclick(self):
        before = xml(node(**{
            "content-desc": "未收藏", "resource-id": "id/fav", "clickable": "true",
            "bounds": "[900,1600][1080,1760]",
        }))
        after = xml(node(**{
            "content-desc": "关注", "resource-id": "id/fav", "clickable": "true",
            "bounds": "[900,1600][1080,1760]",
        }))
        nodes = parse(before)
        with self.assertRaises(RelocateError) as ctx:
            relocate(snapshot_identity(nodes[0]), parse(after), expected_pkg=PKG, require_clickable=True)
        self.assertEqual(ctx.exception.reason, "semantic_conflict")
        receipts = iter([
            {"ok": False, "performed": False, "error": "stale_control", "action_id": "staleA1"},
            {"ok": True, "performed": True, "changed": True, "action_id": "staleA2"},
        ])
        with patch("a11y_bridge.click", side_effect=lambda *a, **k: next(receipts)) as click:
            row = execute_click(nodes[0], nodes, W, H, expected_pkg=PKG, dump_fn=lambda: after)
        labels = [call[0][1] for call in click.call_args_list]
        self.assertNotIn("关注", labels)
        self.assertEqual(click.call_count, 1)
        self.assertFalse(row["verified"])
        self.assertEqual(row["recovery"], "relocate_failed")

    def test_old_search_node_cannot_bind_follow_by_center(self):
        old = parse(xml(node(text="搜索", clickable="true", bounds="[100,100][300,200]")))
        fresh = parse(xml(node(text="关注", clickable="true", bounds="[80,80][320,220]")))
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_for_node(old[0], fresh, W, H)
        self.assertEqual(ctx.exception.reason, "stale_control")
        with patch("a11y_bridge.click") as click:
            row = execute_click(old[0], fresh, W, H, expected_pkg=PKG)
        click.assert_not_called()
        self.assertEqual(row["error"], "stale_control")


class TestFavoriteGuards(unittest.TestCase):
    def test_already_saved_is_skipped(self):
        tree = xml(node(**{
            "content-desc": "已收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        nodes = parse(tree)
        with patch("a11y_bridge.click") as click:
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, kind="favorite", expect="favorite",
                dump_fn=lambda: tree,
            )
        click.assert_not_called()
        self.assertEqual(row["recovery"], "already_in_state")
        self.assertTrue(row["verified"])

    def test_saved_to_unsaved_is_not_favorite_success(self):
        saved = xml(node(**{
            "content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        unsaved_after_wrong = xml(node(**{
            "content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        # Start unsaved, click, readback still unsaved: not success.
        nodes = parse(saved)
        with patch("a11y_bridge.click", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "favkeep",
        }):
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, kind="favorite",
                dump_fn=lambda: unsaved_after_wrong,
            )
        self.assertFalse(row["verified"])

        before = parse(xml(node(**{
            "content-desc": "已收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        })))
        after = parse(xml(node(**{
            "content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        })))
        diff = state_diff(before, after, PKG)
        self.assertIn("favorite_flipped", diff["kinds"])
        self.assertFalse(favorite_transition(before, after, before[0], direction="favorite"))
        self.assertTrue(favorite_transition(before, after, before[0], direction="unfavorite"))

    def test_appeared_saved_control_is_not_success(self):
        before = parse(xml(node(text="首页", clickable="true", bounds="[40,2200][200,2360]")))
        after = parse(xml(node(**{
            "content-desc": "已收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        })))
        diff = state_diff(before, after, PKG)
        self.assertNotIn("favorite_flipped", diff["kinds"])
        self.assertFalse(action_verified(diff, expect="favorite"))

    def test_unknown_favorite_is_rejected_without_click(self):
        nodes = parse(xml(node(text="收藏 93", clickable="true", bounds="[700,2200][900,2360]")))
        with patch("a11y_bridge.click") as click:
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, kind="favorite",
            )
        click.assert_not_called()
        self.assertEqual(row["error"], "favorite_unknown")

    def test_lost_receipt_keeps_performed_none(self):
        tree = xml(node(**{
            "content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        nodes = parse(tree)
        with patch("a11y_bridge.click", return_value={
            "ok": False, "performed": False, "error": "timed out", "action_id": "favlost2",
        }) as click:
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, kind="favorite", dump_fn=lambda: tree,
            )
        click.assert_called_once()
        self.assertIsNone(row["performed"])
        self.assertEqual(row["recovery"], "readback_only")
        self.assertFalse(row["retryable"])

    def test_unsaved_to_saved_same_target_verifies(self):
        before = xml(node(**{
            "content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        after = xml(node(**{
            "content-desc": "已收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        nodes = parse(before)
        with patch("a11y_bridge.click", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "favok01",
        }):
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, kind="favorite", dump_fn=lambda: after,
            )
        self.assertTrue(row["verified"])


class TestSanitizeStructured(unittest.TestCase):
    def test_tree_dumper_password_false_is_accepted(self):
        xml_ok = (
            '<hierarchy><node password="false" text="设置" clickable="true" '
            'enabled="true" bounds="[0,0][10,10]"/></hierarchy>'
        )
        row = {
            "schema_version": SCHEMA_VERSION, "sanitized": True, "goal": "打开设置",
            "pkg": PKG, "history": [], "raw_xml": xml_ok,
        }
        assert_record_clean(row)
        cleaned = sanitize_record(dict(row, sanitized=False))
        self.assertTrue(cleaned["sanitized"])
        self.assertIn('password="false"', cleaned["raw_xml"])

    def test_json_password_and_private_message_are_redacted(self):
        dirty = {
            "schema_version": SCHEMA_VERSION, "sanitized": True, "goal": "查看私信",
            "pkg": PKG, "history": [], "raw_xml": "<hierarchy/>",
            "password": "hunter2", "private_message": "今晚八点老地方见",
        }
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        cleaned = sanitize_record(dirty)
        self.assertEqual(cleaned["password"], "[redacted]")
        self.assertEqual(cleaned["private_message"], "[redacted]")
        blob = json.dumps(cleaned, ensure_ascii=False)
        self.assertNotIn("hunter2", blob)
        self.assertNotIn("今晚八点老地方见", blob)

    def test_password_true_node_text_is_redacted(self):
        dirty = {
            "schema_version": SCHEMA_VERSION, "sanitized": True, "goal": "登录",
            "pkg": PKG, "history": [],
            "raw_xml": (
                '<hierarchy><node password="true" text="secret-pass" clickable="true" '
                'enabled="true" bounds="[0,0][10,10]"/></hierarchy>'
            ),
        }
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        cleaned = sanitize_record(dirty)
        self.assertNotIn("secret-pass", cleaned["raw_xml"])
        self.assertIn("[redacted]", cleaned["raw_xml"])


class TestInputSafety(unittest.TestCase):
    def _field(self, text="", hint="", desc="搜索", pkg=PKG):
        return xml(node(**{
            "package": pkg, "class": "android.widget.EditText", "text": text, "hint": hint,
            "clickable": "true", "editable": "true", "focused": "true",
            "bounds": "[80,120][1000,220]", "content-desc": desc,
        }))

    def test_substring_wlan_does_not_verify(self):
        nodes = parse(self._field())
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}), \
                patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True}):
            row = execute_input(
                nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG,
                dump_fn=lambda: self._field(text="WLAN123"),
            )
        self.assertFalse(row["verified"])

    def test_wrong_app_after_input_is_not_verified(self):
        nodes = parse(self._field())
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}), \
                patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True}):
            row = execute_input(
                nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG,
                dump_fn=lambda: self._field(text="WLAN", pkg="com.android.browser"),
            )
        self.assertFalse(row["verified"])

    def test_input_timeout_keeps_performed_none_and_receipt(self):
        nodes = parse(self._field())
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}), \
                patch("a11y_bridge.set_text", return_value={
                    "ok": False, "performed": False, "error": "timed out", "action_id": "typeout1",
                }):
            row = execute_input(
                nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG, dump_fn=lambda: self._field(),
            )
        self.assertIsNone(row["performed"])
        self.assertIsNotNone(row["receipt"])
        self.assertEqual(row["receipt"]["kind"], "lost")
        self.assertEqual(row["recovery"], "readback_only")

    def test_hint_only_field_can_bind(self):
        tree = self._field(desc="", hint="搜索系统设置项")
        nodes = parse(tree)
        pkg, label, bounds = resolve_editable_for_node(nodes[0], nodes, W, H, expected_pkg=PKG)
        self.assertEqual(label, "搜索系统设置项")
        typed = self._field(text="WLAN", desc="", hint="搜索系统设置项")
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}) as focus, \
                patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True}) as setter:
            row = execute_input(nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG, dump_fn=lambda: typed)
        focus.assert_called_once()
        setter.assert_called_once()
        self.assertTrue(row["verified"])

    def test_ordinary_button_is_not_an_input_target(self):
        nodes = parse(xml(node(text="搜索", clickable="true", bounds="[900,120][1040,220]")))
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_editable_for_node(nodes[0], nodes, W, H, expected_pkg=PKG)
        self.assertEqual(ctx.exception.reason, "not_editable")


class TestPageVsNoise(unittest.TestCase):
    def test_favorite_count_tick_does_not_verify_scroll(self):
        before = parse(xml(
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(**{"content-desc": "未选中，收藏25，按钮", "clickable": "true",
                    "bounds": "[900,1600][1080,1760]"}),
            node(text="视频A", clickable="true", bounds="[40,400][500,900]"),
        ))
        after = parse(xml(
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(**{"content-desc": "未选中，收藏26，按钮", "clickable": "true",
                    "bounds": "[900,1600][1080,1760]"}),
            node(text="视频A", clickable="true", bounds="[40,400][500,900]"),
        ))
        diff = state_diff(before, after, PKG)
        self.assertNotIn("page_changed", diff["kinds"])
        self.assertFalse(action_verified(diff, expect="scroll"))
        self.assertEqual(readback_evidence(after, PKG)["content_count"], 1)

    def test_feed_content_change_can_verify_scroll(self):
        before = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(text="视频A", clickable="true", bounds="[40,400][500,900]"),
        ))
        after_xml = xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(text="视频B", clickable="true", bounds="[40,400][500,900]"),
        )
        with patch("a11y_bridge.scroll", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "scrollc2",
        }):
            row = execute_scroll(before, W, H, expected_pkg=PKG, dump_fn=lambda: after_xml)
        self.assertTrue(row["verified"])
        self.assertIn("content_changed", row["state_diff"]["kinds"])


if __name__ == "__main__":
    unittest.main()
