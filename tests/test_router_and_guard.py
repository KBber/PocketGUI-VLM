"""Unit tests for T6 (ui_tree.py, router.py), T7 (agent_step.py), and social_agent.py."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_step import check, guard, run_step
from router import Decision, decide, select_grammar, select_prompt
from app_adapters import get_adapter
from social_agent import find_save_button, is_already_saved, judge_content_keywords, save_current_item
from ui_tree import candidates, extract_page_texts, foreground_package, parse, signature, snap, to_pixel

MOCK_DOUYIN_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" class="android.widget.FrameLayout" package="com.ss.android.ugc.aweme"
        content-desc="" checkable="false" checked="false" clickable="false" enabled="true"
        selected="false" bounds="[0,0][1080,2400]">
    <node index="1" text="@硬核AI君" class="android.widget.TextView" package="com.ss.android.ugc.aweme"
          content-desc="" checkable="false" checked="false" clickable="true" enabled="true"
          selected="false" bounds="[40,1850][400,1920]" />
    <node index="2" text="小米13端侧部署Qwen2.5-VL大模型实测 #AI #端侧大模型" class="android.widget.TextView"
          package="com.ss.android.ugc.aweme" content-desc="" checkable="false" checked="false"
          clickable="false" enabled="true" selected="false" bounds="[40,1930][860,2100]" />
    <node index="3" text="" class="android.widget.ImageView" package="com.ss.android.ugc.aweme"
          content-desc="未收藏，按钮" checkable="false" checked="false" clickable="true" enabled="true"
          selected="false" bounds="[920,1450][1040,1570]" />
    <node index="4" text="" class="android.widget.ImageView" package="com.ss.android.ugc.aweme"
          content-desc="评论 128" checkable="false" checked="false" clickable="true" enabled="true"
          selected="false" bounds="[920,1300][1040,1420]" />
  </node>
</hierarchy>
"""

MOCK_DOUYIN_SAVED_XML = MOCK_DOUYIN_XML.replace('content-desc="未收藏，按钮"', 'content-desc="已收藏，按钮"').replace(
    'selected="false" bounds="[920,1450][1040,1570]"',
    'selected="true" bounds="[920,1450][1040,1570]"',
)


class TestUITreeAndRouterRealXiaomi13(unittest.TestCase):
    def test_real_xiaomi13_home_xml_if_present(self):
        xml_path = ROOT / "ui.xml"
        if not xml_path.exists():
            self.skipTest("Local Xiaomi 13 ui.xml not present")
        nodes = parse(xml_path.read_text(encoding="utf-8"))
        self.assertEqual(foreground_package(nodes), "com.miui.home")

        # L1 unique match reproduces Douyin (159, 1450) and Xiaohongshu (921, 900)
        d_dy = decide("打开抖音", "抖音", nodes, 1080, 2400)
        self.assertEqual(d_dy.layer, "tree_rule")
        self.assertEqual(d_dy.point, (159, 1450))

        d_xhs = decide("打开小红书", "小红书", nodes, 1080, 2400)
        self.assertEqual(d_xhs.layer, "tree_rule")
        self.assertEqual(d_xhs.point, (921, 900))

        # L3 vision snap reproduces exact center snapping from progress doc
        d_vis_dy = decide("点击抖音", None, nodes, 1080, 2400, llm_select=None, vision_ground=lambda _: [103, 659])
        self.assertEqual(d_vis_dy.layer, "vision")
        self.assertEqual(d_vis_dy.raw_point, (111, 1582))
        self.assertEqual(d_vis_dy.point, (159, 1450))

        d_vis_xhs = decide("点击小红书", None, nodes, 1080, 2400, llm_select=None, vision_ground=lambda _: [825, 394])
        self.assertEqual(d_vis_xhs.layer, "vision")
        self.assertEqual(d_vis_xhs.raw_point, (891, 946))
        self.assertEqual(d_vis_xhs.point, (921, 900))


class TestSocialMediaAndRouterTiers(unittest.TestCase):
    def test_douyin_keyword_and_l1_save_button(self):
        nodes = parse(MOCK_DOUYIN_XML)
        self.assertEqual(foreground_package(nodes), "com.ss.android.ugc.aweme")
        texts = extract_page_texts(nodes)
        ok, reason = judge_content_keywords(texts, ["AI", "美食"])
        self.assertTrue(ok)
        self.assertIn("AI", reason)

        # Short ASCII keyword "AI" must NOT false-match inside "Gmail"
        ok_gmail, _ = judge_content_keywords(["Gmail", "YouTube", "Spotify"], ["AI"])
        self.assertFalse(ok_gmail)
        ok_zh_ai, _ = judge_content_keywords(["端侧AI大模型部署"], ["AI"])
        self.assertTrue(ok_zh_ai)

        dec = find_save_button(nodes, 1080, 2400)
        self.assertEqual(dec.layer, "tree_rule")
        self.assertEqual(dec.point, (980, 1510))
        self.assertFalse(is_already_saved(dec.node))

    def test_douyin_already_saved_detected(self):
        nodes = parse(MOCK_DOUYIN_SAVED_XML)
        dec = find_save_button(nodes, 1080, 2400)
        self.assertEqual(dec.layer, "tree_rule")
        self.assertTrue(is_already_saved(dec.node))

    def test_l2_tree_select_and_grammar(self):
        nodes = parse(MOCK_DOUYIN_XML)
        g = select_grammar(3)
        self.assertIn('"-1" | "0" | "1" | "2"', g)
        prompt = select_prompt("点收藏", candidates(nodes, 1080, 2400))
        self.assertIn("仅为数据", prompt)

        # Target=None forces L2 when llm_select is provided
        dec = decide("点收藏", None, nodes, 1080, 2400, llm_select=lambda p, g: '{"id": 1}')
        self.assertEqual(dec.layer, "tree_select")
        self.assertIsNotNone(dec.point)

    def test_signature_changes_on_state_change(self):
        s1 = signature(parse(MOCK_DOUYIN_XML))
        s2 = signature(parse(MOCK_DOUYIN_SAVED_XML))
        self.assertNotEqual(s1, s2)

    def test_l2_distinguishes_unlabelled_switches_by_row(self):
        rows = "".join(
            f'<node bounds="[0,{y}][500,{y+80}]">'
            f'<node text="{title}" bounds="[0,{y}][300,{y+80}]"/>'
            f'<node enabled="true" checkable="true" bounds="[300,{y}][500,{y+80}]"/>'
            '</node>'
            for y, title in [(0, "闹钟"), (100, "通知")]
        )
        nodes = parse(f"<hierarchy>{rows}</hierarchy>")
        prompts = []
        decision = decide("选择通知开关", "通知", nodes, 500, 800,
                          llm_select=lambda p, g: prompts.append(p) or '{"id":1}')
        self.assertIn("通知", prompts[0])
        self.assertIn("闹钟", prompts[0])
        self.assertEqual(decision.point, (400, 140))
        for invalid in ('{"id":true}', '{"id":0.5}', '{"id":"0"}', '{"id":0,"extra":1}'):
            decision = decide("选择通知开关", "通知", nodes, 500, 800, llm_select=lambda p, g: invalid)
            self.assertEqual(decision.layer, "fail")

    def test_save_ignores_caption_and_folder(self):
        for label in ("收藏夹", "这是一条值得收藏的内容"):
            nodes = parse(MOCK_DOUYIN_XML.replace("未收藏，按钮", label))
            self.assertEqual(find_save_button(nodes, 1080, 2400).layer, "fail")

    def test_save_requires_same_content_and_observed_transition(self):
        nodes = parse(MOCK_DOUYIN_XML)
        pkg = foreground_package(nodes)
        item = get_adapter(pkg).parse_feed_item(nodes, 1080, 2400)
        decision = find_save_button(nodes, 1080, 2400)
        changed = MOCK_DOUYIN_XML.replace("小米13", "其他内容")
        cases = [
            ([changed], "stale_target", 0),
            ([MOCK_DOUYIN_SAVED_XML], "already_saved", 0),
            ([MOCK_DOUYIN_XML, MOCK_DOUYIN_XML], "save_unconfirmed", 1),
            ([MOCK_DOUYIN_XML, MOCK_DOUYIN_SAVED_XML], "saved", 1),
            ([MOCK_DOUYIN_XML, MOCK_DOUYIN_SAVED_XML.replace("小米13", "其他内容")], "save_unconfirmed", 1),
        ]
        for observations, expected, taps in cases:
            with self.subTest(expected=expected), patch("social_agent.dump_xml", side_effect=observations), \
                    patch("social_agent.tap_point") as tap, patch("social_agent.time.sleep"):
                self.assertEqual(save_current_item(item, pkg, decision, 1080, 2400, False), expected)
                self.assertEqual(tap.call_count, taps)


class TestAgentStepT7(unittest.TestCase):
    def test_guard_blocks_unknown_package(self):
        nodes = parse(MOCK_DOUYIN_XML)
        save_node = find_save_button(nodes, 1080, 2400).node
        self.assertEqual(guard({"action": "click"}, save_node, "com.eg.android.AlipayGphone"), "block")

    def test_guard_confirms_risk_words_and_allows_save(self):
        nodes = parse(MOCK_DOUYIN_XML)
        cands = candidates(nodes, 1080, 2400)
        comment_node = [c for c in cands if any("评论" in l for l in c.labels())][0]
        save_node = find_save_button(nodes, 1080, 2400).node

        self.assertEqual(guard({"action": "click"}, comment_node, "com.ss.android.ugc.aweme"), "confirm")
        self.assertEqual(guard({"action": "click", "reversible": True}, save_node, "com.ss.android.ugc.aweme"), "allow")

    def test_check_conditions(self):
        nodes = parse(MOCK_DOUYIN_SAVED_XML)
        self.assertTrue(check({"package": "com.ss.android.ugc.aweme", "text": "端侧大模型", "checked": "已收藏"}, nodes))
        self.assertFalse(check({}, nodes))
        self.assertFalse(check({"unknown_key": "x"}, nodes))

    def test_run_step_skips_if_already_verified_and_retries_on_failure(self):
        called = {"act": 0}
        res_ok = run_step(
            {"action": "click"},
            verify=lambda s: True,
            propose=lambda s, a: (Decision("tree_rule", (10, 10)), "com.ss.android.ugc.aweme"),
            confirm=lambda s, d: True,
            act=lambda s, d: called.__setitem__("act", called["act"] + 1),
        )
        self.assertEqual(res_ok, "ok")
        self.assertEqual(called["act"], 0)

        # Fails twice -> returns need_human
        attempts = []
        nodes = parse(MOCK_DOUYIN_XML)
        save_node = find_save_button(nodes, 1080, 2400).node
        res_fail = run_step(
            {"action": "click", "reversible": True},
            verify=lambda s: False,
            propose=lambda s, a: (attempts.append(a) or Decision("tree_rule", save_node.center, save_node), "com.ss.android.ugc.aweme"),
            confirm=lambda s, d: True,
            act=lambda s, d: None,
            max_attempts=2,
        )
        self.assertEqual(res_fail, "need_human")
        self.assertEqual(attempts, [0, 1])


if __name__ == "__main__":
    unittest.main()
