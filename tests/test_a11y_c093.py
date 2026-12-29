"""C09.3 audit & handoff regressions. Offline mock only; no device, no model."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_identity import RelocateError, relocate, snapshot_content, snapshot_identity
from a11y_runtime import execute_click, execute_input, execute_scroll
from a11y_sanitize import SCHEMA_VERSION, assert_record_clean, review_sanitized, sanitize_record
from a11y_verify import action_verified, favorite_transition, state_diff
from ui_tree import parse

PKG = "com.example.app"
W, H = 1080, 2400
FIXTURE = ROOT / "tests" / "fixtures" / "c09_mock_trees.jsonl"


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


class TestSanitizeDeepAudit(unittest.TestCase):
    def test_evidence_metadata_dict_is_audited_and_redacted(self):
        dirty = {
            "schema_version": SCHEMA_VERSION,
            "sanitized": True,
            "goal": "打开设置",
            "pkg": PKG,
            "history": [],
            "raw_xml": "<hierarchy/>",
            "evidence": {
                "package": PKG,
                "tree_kind": "ready",
                "search_text": "今晚八点老地方见 13800138000 user@example.com",
                "password": "hunter2",
                "private_message": "私信:绝密内容",
                "candidates": [{"label": "13800138000", "bounds": [0, 0, 10, 10], "resource_id": ""}],
            },
        }
        issues = review_sanitized(dirty)
        self.assertTrue(issues)
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        cleaned = sanitize_record(dirty)
        blob = json.dumps(cleaned, ensure_ascii=False)
        for leak in ("今晚八点老地方见", "13800138000", "user@example.com", "hunter2", "绝密内容"):
            self.assertNotIn(leak, blob)
        self.assertEqual(cleaned["evidence"]["search_text"], "[redacted]")
        self.assertEqual(cleaned["evidence"]["password"], "[redacted]")
        self.assertEqual(review_sanitized(cleaned), [])

    def test_json_node_extra_keys_and_password_label_are_audited(self):
        dirty = {
            "schema_version": SCHEMA_VERSION,
            "sanitized": True,
            "goal": "登录",
            "pkg": PKG,
            "history": [],
            "nodes": [
                {"password": True, "label": "SYNTHETIC_PIN", "bounds": [0, 0, 10, 10]},
                {
                    "class": "android.widget.TextView",
                    "label": "13800138000",
                    "private_message": "绝密聊天",
                    "bounds": [0, 0, 10, 10],
                },
            ],
        }
        self.assertTrue(review_sanitized(dirty))
        with self.assertRaises(ValueError):
            assert_record_clean(dirty)
        cleaned = sanitize_record(dirty)
        blob = json.dumps(cleaned, ensure_ascii=False)
        self.assertNotIn("SYNTHETIC_PIN", blob)
        self.assertNotIn("13800138000", blob)
        self.assertNotIn("绝密聊天", blob)
        self.assertEqual(cleaned["nodes"][0]["label"], "[redacted]")
        self.assertEqual(review_sanitized(cleaned), [])

    def test_fixture_search_fail_does_not_leak_raw_edittext_in_evidence(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
        sf = [row for row in rows if row.get("scenario") == "search_fail"][0]
        blob = json.dumps(sf, ensure_ascii=False)
        self.assertNotIn("不存在的词", blob)
        self.assertEqual(sf["evidence"]["search_text"], "[redacted]")
        self.assertEqual(review_sanitized(sf), [])
        assert_record_clean(sf)


class TestContainerChildRelocate(unittest.TestCase):
    def _row_xml(self, child_text: str, bounds: str = "[0,100][1080,260]") -> str:
        return (
            "<hierarchy>"
            f'<node package="{PKG}" resource-id="id/row" class="android.widget.LinearLayout" '
            f'text="" content-desc="" clickable="true" enabled="true" bounds="{bounds}">'
            f'<node package="{PKG}" text="{child_text}" clickable="false" enabled="true" '
            'bounds="[60,140][320,220]"/>'
            "</node></hierarchy>"
        )

    def test_stale_parent_row_with_changed_child_text_refuses_reclick(self):
        before = parse(self._row_xml("我的设备"))
        after_xml = self._row_xml("关注")
        child = [n for n in before if n.attr.get("text") == "我的设备"][0]
        receipts = iter([
            {"ok": False, "performed": False, "error": "stale_control", "action_id": "rowA1"},
            {"ok": True, "performed": True, "changed": True, "action_id": "rowA2"},
        ])
        with patch("a11y_bridge.click", side_effect=lambda *a, **k: next(receipts)) as click:
            res = execute_click(child, before, W, H, expected_pkg=PKG, dump_fn=lambda: after_xml)
        self.assertEqual(click.call_count, 1)
        self.assertEqual(res["error"], "semantic_conflict")
        self.assertEqual(res["recovery"], "relocate_failed")
        self.assertFalse(res["verified"])

    def test_stale_parent_row_with_same_child_text_relocates_after_shift(self):
        before = parse(self._row_xml("我的设备", "[0,100][1080,260]"))
        shifted_xml = self._row_xml("我的设备", "[0,260][1080,420]")
        landed_xml = xml(node(text="全部参数与信息", clickable="true", bounds="[0,200][1080,360]"))
        child = [n for n in before if n.attr.get("text") == "我的设备"][0]
        dumps = iter([shifted_xml, landed_xml])
        receipts = iter([
            {"ok": False, "performed": False, "error": "stale_control", "action_id": "rowB1"},
            {"ok": True, "performed": True, "changed": True, "action_id": "rowB2"},
        ])
        with patch("a11y_bridge.click", side_effect=lambda *a, **k: next(receipts)) as click:
            res = execute_click(child, before, W, H, expected_pkg=PKG, dump_fn=lambda: next(dumps))
        self.assertEqual(click.call_count, 2)
        self.assertEqual(click.call_args_list[1][0][1], "我的设备")
        self.assertEqual(click.call_args_list[1][0][2], (0, 260, 1080, 420))
        self.assertTrue(res["verified"])
        self.assertTrue(res["target"]["relocated"])


class TestContentIdentityAndFavoriteGuards(unittest.TestCase):
    def test_viewpager_desc_does_not_mask_video_change(self):
        dy1 = parse(xml(
            node(
                package="com.ss.android.ugc.aweme",
                **{"class": "androidx.viewpager.widget.ViewPager", "content-desc": "视频"},
                scrollable="true",
                bounds="[0,0][1080,2400]",
            ),
            node(package="com.ss.android.ugc.aweme", text="视频甲标题", clickable="true", bounds="[40,1800][800,1900]"),
            node(
                package="com.ss.android.ugc.aweme",
                **{"content-desc": "未收藏", "resource-id": "id/fav"},
                clickable="true",
                bounds="[920,1480][1060,1620]",
            ),
        ))
        dy2 = parse(xml(
            node(
                package="com.ss.android.ugc.aweme",
                **{"class": "androidx.viewpager.widget.ViewPager", "content-desc": "视频"},
                scrollable="true",
                bounds="[0,0][1080,2400]",
            ),
            node(package="com.ss.android.ugc.aweme", text="视频乙标题", clickable="true", bounds="[40,1800][800,1900]"),
            node(
                package="com.ss.android.ugc.aweme",
                **{"content-desc": "已收藏", "resource-id": "id/fav"},
                clickable="true",
                bounds="[920,1480][1060,1620]",
            ),
        ))
        self.assertEqual(snapshot_content(dy1, "com.ss.android.ugc.aweme").title, "视频甲标题")
        self.assertEqual(snapshot_content(dy2, "com.ss.android.ugc.aweme").title, "视频乙标题")
        self.assertFalse(
            favorite_transition(dy1, dy2, dy1[2], direction="favorite", expected_pkg="com.ss.android.ugc.aweme")
        )

    def test_container_id_alone_cannot_prove_same_content(self):
        c1 = parse(xml(
            node(**{"resource-id": "id/content", "text": "笔记甲", "bounds": "[0,0][1080,2000]"}),
            node(**{"content-desc": "未收藏", "resource-id": "id/fav", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        c2 = parse(xml(
            node(**{"resource-id": "id/content", "text": "@作者乙", "bounds": "[0,0][1080,2000]"}),
            node(**{"content-desc": "已收藏", "resource-id": "id/fav", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        self.assertFalse(favorite_transition(c1, c2, c1[1], direction="favorite", expected_pkg=PKG))

    def test_action_verified_favorite_rejects_content_change(self):
        na = parse(xml(
            node(text="笔记甲", bounds="[40,400][800,520]"),
            node(**{"content-desc": "未收藏", "resource-id": "id/fav", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        nb = parse(xml(
            node(text="笔记乙", bounds="[40,400][800,520]"),
            node(**{"content-desc": "已收藏", "resource-id": "id/fav", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        diff = state_diff(na, nb, PKG)
        self.assertIn("content_changed", diff["kinds"])
        self.assertNotIn("favorite_flipped", diff["kinds"])
        self.assertFalse(action_verified(diff, expect="favorite"))

    def test_stale_saved_node_on_unsaved_tree_is_rejected_as_stale(self):
        old_saved = parse(xml(
            node(text="笔记甲", bounds="[40,400][800,520]"),
            node(**{"content-desc": "已收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        cur_unsaved = parse(xml(
            node(text="笔记甲", bounds="[40,400][800,520]"),
            node(**{"content-desc": "未收藏", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        with patch("a11y_bridge.click") as click:
            res = execute_click(old_saved[1], cur_unsaved, W, H, expected_pkg=PKG, kind="favorite")
        click.assert_not_called()
        self.assertFalse(res["verified"])
        self.assertEqual(res["error"], "stale_control")
        self.assertIsNone(res["recovery"])


class TestInputOverwriteAndFeedScroll(unittest.TestCase):
    def test_execute_input_overwriting_existing_text_verifies(self):
        before_xml = xml(node(
            **{
                "resource-id": "id/search",
                "class": "android.widget.EditText",
                "text": "旧词",
                "hint": "搜索",
                "content-desc": "搜索",
                "clickable": "true",
                "editable": "true",
                "focused": "true",
                "bounds": "[80,120][1000,220]",
            }
        ))
        after_xml = xml(node(
            **{
                "resource-id": "id/search",
                "class": "android.widget.EditText",
                "text": "WLAN",
                "hint": "搜索",
                "content-desc": "搜索",
                "clickable": "true",
                "editable": "true",
                "focused": "true",
                "bounds": "[80,120][1000,220]",
            }
        ))
        nodes = parse(before_xml)
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True}), \
                patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True}):
            res = execute_input(nodes[0], nodes, "WLAN", W, H, expected_pkg=PKG, dump_fn=lambda: after_xml)
        self.assertTrue(res["verified"])
        self.assertIsNone(res["recovery"])

    def test_scroll_from_unsaved_video_to_saved_video_verifies_scroll(self):
        before = parse(xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="视频A", clickable="true", bounds="[40,400][500,900]"),
            node(**{"content-desc": "未收藏", "resource-id": "id/fav", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        ))
        after_xml = xml(
            node(scrollable="true", bounds="[0,0][1080,2400]"),
            node(text="视频B", clickable="true", bounds="[40,400][500,900]"),
            node(**{"content-desc": "已收藏", "resource-id": "id/fav", "clickable": "true", "bounds": "[900,1600][1080,1760]"}),
        )
        with patch("a11y_bridge.scroll", return_value={"ok": True, "performed": True, "changed": True}):
            res = execute_scroll(before, W, H, expected_pkg=PKG, dump_fn=lambda: after_xml)
        self.assertTrue(res["verified"])
        self.assertIn("scroll_changed", res["state_diff"]["kinds"])
        self.assertNotIn("favorite_flipped", res["state_diff"]["kinds"])

    def test_json_secret_redaction_and_review(self):
        from a11y_sanitize import pii_hits, redact_text

        dirty_samples = [
            '{"password":"hunter2","ok":1}',
            '{"token": "Bearer secret val", "x": 1}',
            '{"昵称": "zhangsan", "账号": "alice_99"}',
            '{"私信": "你好明天见"}',
        ]
        for raw in dirty_samples:
            with self.subTest(raw=raw):
                self.assertTrue(pii_hits(raw))
                self.assertTrue(review_sanitized({"note": raw}))
                cleaned = redact_text(raw)
                self.assertNotIn("hunter2", cleaned)
                self.assertNotIn("secret val", cleaned)
                self.assertNotIn("zhangsan", cleaned)
                self.assertNotIn("alice_99", cleaned)
                self.assertNotIn("你好明天见", cleaned)
                self.assertEqual(pii_hits(cleaned), [])
                self.assertEqual(review_sanitized({"note": cleaned}), [])

        # Safe boolean/null/empty/already-redacted values must not false-positive
        for safe in (
            '{"password": false, "token": "", "cookie": null, "secret": "[redacted]"}',
            'password="false" token=[redacted]',
            '{"action":"click","id":1}',
        ):
            with self.subTest(safe=safe):
                self.assertEqual(pii_hits(safe), [])
                self.assertEqual(review_sanitized({"note": safe}), [])


if __name__ == "__main__":
    unittest.main()
