"""C09.2 audit counterexamples. Offline mock only; no device, no model."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_executor import A11yActionRejected, resolve_click_for_node
from a11y_identity import RelocateError, relocate, snapshot_content, snapshot_identity
from a11y_runtime import execute_click, execute_scroll
from a11y_sanitize import SCHEMA_VERSION, assert_record_clean, review_sanitized, sanitize_record
from a11y_verify import action_verified, favorite_transition, state_diff
from ui_tree import parse

PKG = "com.example.app"
W, H = 1080, 2400
FIXTURE = ROOT / "tests" / "fixtures" / "c09_mock_trees.jsonl"
ACTION_KEYS = frozenset({"action", "id", "text"})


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


def note_tree(title: str, favorite: str, pkg: str = PKG, author: str = "") -> str:
    rows = [node(package=pkg, text=title, bounds="[40,400][800,520]")]
    if author:
        rows.append(node(package=pkg, text=author, bounds="[40,530][400,580]"))
    rows.append(node(**{
        "package": pkg, "content-desc": favorite, "clickable": "true",
        "resource-id": "id/fav", "bounds": "[900,1600][1080,1760]",
    }))
    return xml(*rows)


class TestContentIdentity(unittest.TestCase):
    def test_note_a_unsaved_to_note_b_saved_is_not_success(self):
        before = parse(note_tree("笔记甲", "未收藏"))
        after = parse(note_tree("笔记乙", "已收藏"))
        self.assertFalse(favorite_transition(before, after, before[1], direction="favorite"))
        nodes = before
        with patch("a11y_bridge.click", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "favswp1",
        }):
            row = execute_click(
                nodes[1], nodes, W, H, expected_pkg=PKG, kind="favorite",
                dump_fn=lambda: note_tree("笔记乙", "已收藏"),
            )
        self.assertFalse(row["verified"])

    def test_other_app_saved_is_not_success(self):
        before = parse(note_tree("笔记甲", "未收藏"))
        after = parse(note_tree("笔记甲", "已收藏", pkg="com.other.app"))
        self.assertFalse(favorite_transition(
            before, after, before[1], direction="favorite", expected_pkg=PKG,
        ))
        with patch("a11y_bridge.click", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "favapp1",
        }):
            row = execute_click(
                before[1], before, W, H, expected_pkg=PKG, kind="favorite",
                dump_fn=lambda: note_tree("笔记甲", "已收藏", pkg="com.other.app"),
            )
        self.assertFalse(row["verified"])

    def test_stale_content_switch_does_not_click_new_favorite(self):
        before_xml = note_tree("笔记甲", "未收藏")
        after_xml = note_tree("笔记乙", "未收藏")
        nodes = parse(before_xml)
        receipts = iter([
            {"ok": False, "performed": False, "error": "stale_control", "action_id": "staleC1"},
            {"ok": True, "performed": True, "changed": True, "action_id": "staleC2"},
        ])
        with patch("a11y_bridge.click", side_effect=lambda *a, **k: next(receipts)) as click:
            row = execute_click(
                nodes[1], nodes, W, H, expected_pkg=PKG, kind="favorite",
                dump_fn=lambda: after_xml,
            )
        self.assertEqual(click.call_count, 1)
        self.assertFalse(row["verified"])
        self.assertEqual(row["error"], "content_changed")
        self.assertEqual(row["recovery"], "relocate_failed")

    def test_unknown_content_refuses_favorite_click(self):
        tree = xml(node(**{
            "content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]",
        }))
        nodes = parse(tree)
        self.assertFalse(snapshot_content(nodes, PKG).known())
        with patch("a11y_bridge.click") as click:
            row = execute_click(
                nodes[0], nodes, W, H, expected_pkg=PKG, kind="favorite",
            )
        click.assert_not_called()
        self.assertEqual(row["error"], "content_unknown")
        self.assertFalse(row["verified"])

    def test_same_note_unsaved_to_saved_still_verifies(self):
        before = note_tree("笔记甲", "未收藏", author="@作者甲")
        after = note_tree("笔记甲", "已收藏", author="@作者甲")
        nodes = parse(before)
        with patch("a11y_bridge.click", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "favok92",
        }):
            row = execute_click(
                nodes[2], nodes, W, H, expected_pkg=PKG, kind="favorite",
                dump_fn=lambda: after,
            )
        self.assertTrue(row["verified"])
        self.assertTrue(favorite_transition(
            nodes, parse(after), nodes[2], direction="favorite", expected_pkg=PKG,
        ))


class TestClickBypass(unittest.TestCase):
    def test_shared_desc_cannot_hide_search_to_follow_conflict(self):
        old = parse(xml(node(text="搜索", **{
            "content-desc": "工具栏", "clickable": "true", "bounds": "[40,40][200,120]",
        })))[0]
        fresh = parse(xml(node(text="关注", **{
            "content-desc": "工具栏", "clickable": "true", "bounds": "[40,40][200,120]",
        })))
        with self.assertRaises(RelocateError) as ctx:
            relocate(snapshot_identity(old), fresh, expected_pkg=PKG, require_clickable=True)
        self.assertEqual(ctx.exception.reason, "semantic_conflict")
        before_xml = xml(node(text="搜索", **{
            "content-desc": "工具栏", "clickable": "true", "bounds": "[40,40][200,120]",
        }))
        after_xml = xml(node(text="关注", **{
            "content-desc": "工具栏", "clickable": "true", "bounds": "[40,40][200,120]",
        }))
        nodes = parse(before_xml)
        receipts = iter([
            {"ok": False, "performed": False, "error": "stale_control", "action_id": "staleD1"},
            {"ok": True, "performed": True, "changed": True, "action_id": "staleD2"},
        ])
        with patch("a11y_bridge.click", side_effect=lambda *a, **k: next(receipts)) as click:
            row = execute_click(nodes[0], nodes, W, H, expected_pkg=PKG, dump_fn=lambda: after_xml)
        labels = [call[0][1] for call in click.call_args_list]
        self.assertEqual(click.call_count, 1)
        self.assertNotIn("关注", labels)
        self.assertFalse(row["verified"])
        self.assertEqual(row["recovery"], "relocate_failed")

    def test_overlapping_search_text_does_not_bind_follow_button(self):
        tree = parse(
            "<hierarchy>"
            f'<node package="{PKG}" text="搜索" clickable="false" enabled="true" bounds="[100,100][300,200]"/>'
            f'<node package="{PKG}" text="关注" clickable="true" enabled="true" bounds="[80,80][320,220]"/>'
            "</hierarchy>"
        )
        search = [n for n in tree if n.attr.get("text") == "搜索"][0]
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_for_node(search, tree, W, H)
        self.assertEqual(ctx.exception.reason, "not_clickable")
        with patch("a11y_bridge.click") as click:
            row = execute_click(search, tree, W, H, expected_pkg=PKG)
        click.assert_not_called()
        self.assertEqual(row["error"], "not_clickable")

    def test_inner_child_still_binds_clickable_parent(self):
        tree = parse(
            "<hierarchy>"
            f'<node package="{PKG}" text="" clickable="true" enabled="true" bounds="[0,100][1080,260]">'
            f'<node package="{PKG}" text="我的设备" clickable="false" enabled="true" bounds="[60,140][320,220]"/>'
            "</node></hierarchy>"
        )
        child = [n for n in tree if n.attr.get("text") == "我的设备"][0]
        self.assertEqual(
            resolve_click_for_node(child, tree, W, H),
            (PKG, "我的设备", (0, 100, 1080, 260)),
        )


class TestSanitizeNodeContext(unittest.TestCase):
    def test_json_password_node_pin_is_redacted(self):
        dirty = {
            "schema_version": SCHEMA_VERSION, "sanitized": True, "goal": "登录", "pkg": PKG,
            "history": [], "nodes": [{"password": True, "text": "SYNTHETIC_PIN", "editable": True}],
        }
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        self.assertTrue(review_sanitized(dirty))
        cleaned = sanitize_record(dirty)
        blob = json.dumps(cleaned, ensure_ascii=False)
        self.assertNotIn("SYNTHETIC_PIN", blob)
        self.assertEqual(cleaned["nodes"][0]["text"], "[redacted]")
        self.assertTrue(cleaned["sanitized"])
        self.assertEqual(review_sanitized(cleaned), [])

    def test_edittext_private_input_is_redacted_by_default(self):
        dirty = {
            "schema_version": SCHEMA_VERSION, "sanitized": False, "goal": "输入", "pkg": PKG,
            "history": [],
            "raw_xml": (
                f'<hierarchy><node package="{PKG}" class="android.widget.EditText" text="今晚八点老地方见" '
                'editable="true" clickable="true" enabled="true" password="false" bounds="[0,0][100,40]"/></hierarchy>'
            ),
        }
        cleaned = sanitize_record(dirty)
        self.assertNotIn("今晚八点老地方见", cleaned["raw_xml"])
        self.assertIn("[redacted]", cleaned["raw_xml"])
        self.assertEqual(review_sanitized(cleaned), [])

    def test_json_edittext_private_input_is_redacted(self):
        dirty = {
            "schema_version": SCHEMA_VERSION, "sanitized": True, "goal": "输入", "pkg": PKG,
            "history": [],
            "nodes": [{
                "class": "android.widget.EditText", "editable": True,
                "text": "今晚八点老地方见", "password": False,
            }],
        }
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        cleaned = sanitize_record(dirty)
        self.assertEqual(cleaned["nodes"][0]["text"], "[redacted]")
        self.assertNotIn("今晚八点老地方见", json.dumps(cleaned, ensure_ascii=False))

    def test_empty_input_and_public_button_are_kept(self):
        row = {
            "schema_version": SCHEMA_VERSION, "sanitized": False, "goal": "打开设置", "pkg": PKG,
            "history": [],
            "raw_xml": (
                f'<hierarchy><node package="{PKG}" class="android.widget.EditText" text="" '
                'hint="搜索系统设置项" editable="true" clickable="true" enabled="true" '
                'password="false" bounds="[0,0][100,40]"/>'
                f'<node package="{PKG}" text="设置" clickable="true" enabled="true" '
                'password="false" bounds="[40,200][240,400]"/></hierarchy>'
            ),
        }
        cleaned = sanitize_record(row)
        self.assertIn('text=""', cleaned["raw_xml"])
        self.assertIn("搜索系统设置项", cleaned["raw_xml"])
        self.assertIn("设置", cleaned["raw_xml"])


class TestPageDiffSplit(unittest.TestCase):
    def test_favorite_flip_is_not_page_or_scroll_success(self):
        before_xml = xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="笔记甲", bounds="[40,400][800,520]"),
            node(**{"content-desc": "未收藏", "clickable": "true",
                    "bounds": "[900,1600][1080,1760]"}),
        )
        after_xml = xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="笔记甲", bounds="[40,400][800,520]"),
            node(**{"content-desc": "已收藏", "clickable": "true",
                    "bounds": "[900,1600][1080,1760]"}),
        )
        before = parse(before_xml)
        after = parse(after_xml)
        diff = state_diff(before, after, PKG)
        self.assertIn("favorite_flipped", diff["kinds"])
        self.assertIn("control_state_changed", diff["kinds"])
        self.assertNotIn("page_changed", diff["kinds"])
        self.assertFalse(action_verified(diff, expect="page"))
        self.assertFalse(action_verified(diff, expect="scroll"))
        with patch("a11y_bridge.scroll", return_value={
            "ok": True, "performed": True, "changed": True, "action_id": "scrfav1",
        }):
            row = execute_scroll(
                before, W, H, expected_pkg=PKG, dump_fn=lambda: after_xml,
            )
        self.assertFalse(row["verified"])

    def test_feed_change_is_scroll_not_favorite(self):
        before = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(text="视频A", clickable="true", bounds="[40,400][500,900]"),
        ))
        after = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="首页", clickable="true", bounds="[40,2200][200,2360]"),
            node(text="视频B", clickable="true", bounds="[40,400][500,900]"),
        ))
        diff = state_diff(before, after, PKG)
        self.assertIn("content_changed", diff["kinds"])
        self.assertIn("scroll_changed", diff["kinds"])
        self.assertNotIn("page_changed", diff["kinds"])
        self.assertTrue(action_verified(diff, expect="scroll"))
        self.assertFalse(action_verified(diff, expect="favorite"))


class TestB04StandardActionFields(unittest.TestCase):
    def test_target_action_keeps_only_standard_fields(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 11)
        for row in rows:
            action = row.get("target_action") or {}
            extra = [key for key in action if key not in ACTION_KEYS]
            self.assertEqual(extra, [], msg=row.get("scenario"))
            self.assertIn("target_label", row)
            self.assertIn("target_bounds", row)
            if action.get("action") == "click":
                self.assertEqual(set(action), {"action"})
            if action.get("action") == "type":
                self.assertEqual(action.get("text"), "WLAN")


if __name__ == "__main__":
    unittest.main()
