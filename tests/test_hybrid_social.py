import io
import json
import unittest
from unittest.mock import Mock, patch

import hybrid_agent as hybrid
from hybrid_intent import SocialTask, Utterance, route
import social_agent as social
from ui_tree import parse


A = "打开抖音，刷 5 条 AI / 端侧大模型相关视频，跳过直播和广告，相关的帮我收藏"
B = "去小红书搜端侧大模型，点进相关干货笔记收藏并返回"


class TestSocialIntent(unittest.TestCase):
    def test_plans(self):
        for text, plan in [
            (A, SocialTask("抖音", "browse", "ai/端侧大模型", 5, True, True)),
            (B, SocialTask("小红书", "search", "端侧大模型", 1, True, True)),
            ("嗯，帮我去哔哩哔哩搜一下本地部署", SocialTask("B站", "search", "本地部署", 1)),
            ("打开抖音刷五条AI视频相关的帮我收藏", SocialTask("抖音", "browse", "ai", 5, True, True)),
            ("在B站刷两条视频", SocialTask("B站", "browse", "", 2)),
            ("抖音，嗯，刷最多十条信息流", SocialTask("抖音", "browse", "", 10)),
        ]:
            for source in ("text", "asr"):
                with self.subTest(text=text, source=source):
                    self.assertEqual(route(Utterance(text, source)).social, plan)

    def test_zero_action(self):
        executor = Mock()
        for text in [A + "算了", A + "别收藏", B + "停下", "去抖音刷两条不对改为三条",
                     "抖音刷五条视频帮我收藏", "小红书搜", "抖音刷0条", "抖音刷十一条", "抖音刷99条",
                     "抖音刷五条AI视频然后打开小红书", "抖音刷五条AI视频无需收藏", "停下",
                     *[B + word for word in ("评论", "发帖", "私信", "关注", "下单", "支付", "转发", "点赞")]]:
            with self.subTest(text=text):
                result = hybrid.run(Utterance(text, "asr"), social_executor=executor)
                self.assertNotEqual(result["status"], "ready")
                self.assertEqual(result["actions"], 0)
        hybrid.run(Utterance(A, "asr", False), social_executor=executor)
        executor.assert_not_called()

    def test_dry_run(self):
        with patch("sys.argv", ["hybrid_agent.py", "--asr-text", B, "--dry-run", "--social-llm"]), \
                patch("sys.stdout", new_callable=io.StringIO) as out, patch.object(social, "run_social") as live:
            self.assertEqual(hybrid.main(), 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result["actions"], 0)
            self.assertTrue(result["plan"]["save"])
            live.assert_not_called()

    def test_voice_stop(self):
        control = hybrid.SocialControl()
        control.accept(Utterance("停下", "asr", False))
        self.assertFalse(control.stopped.is_set())
        control.accept(Utterance("别收藏", "asr"))
        with patch.object(social, "_dump_tree") as dump:
            result = hybrid.run_voice(b"pcm", lambda _: (A, True), control=control,
                                      social_executor=lambda plan, **kw: social.run_social(plan, 1080, 2400, **kw))
            self.assertEqual((result["status"], result["actions"]), ("cancelled", 0))
            dump.assert_not_called()


class TestSocialExecution(unittest.TestCase):
    def test_mid_run_stop_prevents_next_dispatch(self):
        control = hybrid.SocialControl()
        report = {"actions": 0}
        token = social._SESSION.set((control.stopped.is_set, report))
        try:
            control.accept(Utterance("算了", "asr"))
            with patch("a11y_bridge.back") as back, self.assertRaises(social.SocialStop):
                social._navigate_back(social.APP_PACKAGE_MAP["小红书"], ui_backend="a11y")
            back.assert_not_called()
            self.assertEqual(report["actions"], 0)
        finally:
            social._SESSION.reset(token)

    def test_model_cannot_grant_save(self):
        plan = route(Utterance("抖音刷五条AI视频")).social
        adapter = Mock()
        adapter.parse_feed_item.return_value = social.ContentItem(app_mode="feed", caption="AI部署")
        with patch.object(social, "get_adapter", return_value=adapter), \
                patch.object(social, "judge_content_llm", return_value=(True, "ok", 1)), \
                patch.object(social, "save_current_item") as toggle:
            self.assertEqual(social._assess(plan, [], "test", 1080, 2400, "local", {}), "view")
            self.assertFalse(social._relevance("旅行风景", "ai", "local", {}))
            toggle.assert_not_called()

    def test_live_marker_in_header(self):
        pkg = social.APP_PACKAGE_MAP["抖音"]
        for y, live in [(120, False), (1500, True)]:
            nodes = parse(f'<hierarchy><node package="{pkg}" text="正在直播" '
                          f'bounds="[100,{y}][300,{y + 100}]"/></hierarchy>')
            self.assertEqual(social._social_item(social.get_adapter(pkg), nodes, 1080, 2400).is_live, live)

    def test_model_timeout_and_invalid_endpoint(self):
        with patch.object(social, "chat", side_effect=TimeoutError()), self.assertRaises(social.SocialStop):
            social._relevance("AI部署", "ai", "local", {})
        plan = route(Utterance(B)).social
        self.assertEqual(social.run_social(plan, 1080, 2400, model_url="https://example.org")["actions"], 0)

    def test_model_agreement_and_verified_toggle(self):
        plan = route(Utterance(A)).social
        pkg = social.APP_PACKAGE_MAP["抖音"]
        def page(state):
            return parse(f'<hierarchy><node package="{pkg}" text="AI部署" bounds="[0,1700][800,1900]"/>'
                         f'<node package="{pkg}" content-desc="{state}收藏" clickable="true" enabled="true" '
                         'bounds="[910,1550][1080,1750]"/></hierarchy>')
        with patch.object(social, "judge_content_llm", return_value=(True, "ok", 1)), \
                patch.object(social, "parse", side_effect=[page("未"), page("已")]), \
                patch.object(social, "_dump_tree", return_value="xml"), patch.object(social.time, "sleep"), \
                patch.object(social, "_click_node", return_value=(True, "ok")) as click:
            self.assertEqual(social._assess(plan, page("未"), pkg, 1080, 2400, "local", {}), "saved")
            click.assert_called_once()

    def test_feed_report_without_save_is_partial(self):
        task = route(Utterance(A)).social
        pkg = social.APP_PACKAGE_MAP[task.app]
        xml = f'<hierarchy><node package="{pkg}" bounds="[0,0][1080,2400]"/></hierarchy>'
        def missed(*args):
            args[5]["items"].append({"outcome": "skip_relevance"})
        with patch.object(social, "_dump_tree", return_value=xml), patch.object(social, "_social_loop", missed):
            result = social.run_social(task, 1080, 2400)
            self.assertEqual((result["status"], result["reason"]), ("partial", "no_verified_save"))
            self.assertNotIn("saved", result["verified"])

    def test_duplicate_pager_disambiguation(self):
        pkg = social.APP_PACKAGE_MAP["抖音"]
        def pager(label):
            return (f'<node package="{pkg}" enabled="true" scrollable="true" bounds="[0,121][1080,2221]" '
                    f'class="androidx.viewpager.widget.ViewPager" content-desc="{label}"/>')
        token = social._SESSION.set((lambda: False, {"actions": 0}))
        try:
            with patch("a11y_bridge.scroll", return_value={"ok": True, "performed": True, "changed": True}) as scroll:
                for label, expected in [("视频", False), ("", True)]:
                    nodes = parse("<hierarchy>" + pager("视频") + pager(label) + "</hierarchy>")
                    ok, _ = social._advance_page(nodes, pkg, 1080, 2400, ui_backend="a11y")
                    self.assertEqual(ok, expected)
                scroll.assert_called_once_with(pkg, "forward", bounds=(0, 121, 1080, 2221),
                                               label="视频", readback=False)
        finally:
            social._SESSION.reset(token)
