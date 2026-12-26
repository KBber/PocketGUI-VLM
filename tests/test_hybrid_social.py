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
    def test_final_pause_blocks_next_bridge_action(self):
        for pause in ("停一下", "等等先停一下", "等一下", "暂停", "等等，先停一下！", "等一下。", "等等...先停一下"):
            for prefix in ("", "打开抖音刷五条视频", B + "，"):
                with self.subTest(text=prefix + pause), patch("a11y_bridge.back", return_value={"ok": True}) as back:
                    control = hybrid.SocialControl()
                    report = {"actions": 0}
                    token = social._SESSION.set((control.stopped.is_set, report))
                    try:
                        pkg = social.APP_PACKAGE_MAP["小红书"]
                        text = prefix + pause
                        control.accept(Utterance(text, "asr", False))
                        rejected = Utterance("今天天气", "asr")
                        self.assertEqual(route(rejected).status, "reject")
                        control.accept(rejected)
                        self.assertFalse(control.stopped.is_set())
                        self.assertTrue(social._navigate_back(pkg, ui_backend="a11y"))
                        final = Utterance(text, "asr")
                        self.assertEqual(route(final).status, "cancelled")
                        control.accept(final)
                        self.assertTrue(control.stopped.is_set())
                        control.accept(Utterance(A, "asr"))
                        with self.assertRaisesRegex(social.SocialStop, "cancelled"):
                            social._navigate_back(pkg, ui_backend="a11y")
                        self.assertEqual((report["actions"], back.call_count), (1, 1))
                    finally:
                        social._SESSION.reset(token)

    def test_pause_words_in_content(self):
        for text in ("等一下的故事", "停一下看看风景"):
            plan = route(Utterance("小红书搜" + text, "asr"))
            self.assertEqual(plan.social.topic, text)
        for text in ("停一下", "等一下", "等等先停一下", "暂停"):
            note = route(Utterance("记一条便签：" + text, "asr"))
            self.assertEqual(note.status, "confirm")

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
            with patch.object(social, "health", return_value=(True, "ok")):
                result = social.run_social(task, 1080, 2400, model_url="http://127.0.0.1:8080")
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


class TestSocialB03(unittest.TestCase):
    def test_runtime_training_contract_and_cache(self):
        from scripts.build_b03_text_data import format_social_prompt
        text = "端侧大模型" + "推理实测" * 60
        expected = format_social_prompt("端侧大模型", ["正文与标签: " + text, "作者: @匿名"])
        token = social._SESSION.set((lambda: False, {"actions": 0}))
        try:
            with patch.object(social, "chat", return_value=('{"save": true}', {}, .2)) as model:
                self.assertTrue(social._relevance(text, "端侧大模型", "local", {}))
                args = model.call_args.kwargs
                self.assertEqual(args["messages"], [{"role": "user", "content": expected}])
                self.assertFalse(args["cache_prompt"])
                self.assertEqual(args["grammar"], social.SAVE_DECISION_GRAMMAR)
        finally:
            social._SESSION.reset(token)

    def test_no_model_no_live_save(self):
        with patch.object(social, "_dump_tree") as dump:
            result = social.run_social(route(Utterance(B)).social, 1080, 2400)
            self.assertEqual((result["reason"], result["actions"]), ("social_model_required", 0))
            dump.assert_not_called()

    def test_relevance_gate_for_both_apps(self):
        for app, topic, caption in [
            ("小红书", "端侧大模型", "端侧大模型部署，实测手机量化推理"),
            ("抖音", "端侧视觉模型", "端侧视觉模型的离线应用与性能"),
        ]:
            task = SocialTask(app, "browse", topic, 1, True, True)
            pkg = social.APP_PACKAGE_MAP[app]
            for text, answer, expected in [
                (caption, True, "saved"), (caption, False, "skip_relevance"),
                ("周末看海与旅行摄影", True, "skip_relevance"),
                ("旅行摄影" * 30 + topic, True, "skip_relevance"),
            ]:
                with self.subTest(app=app, answer=answer, expected=expected):
                    adapter = Mock()
                    adapter.parse_feed_item.return_value = social.ContentItem(app_mode="feed", caption=text)
                    button = Mock(candidate_count=1)
                    button.node.bounds = (602, 2200, 850, 2356)
                    with patch.object(social, "get_adapter", return_value=adapter), \
                            patch.object(social, "judge_content_llm", return_value=(answer, "ok", 5)), \
                            patch.object(social, "find_save_button", return_value=button), \
                            patch.object(social, "save_current_item", return_value="saved") as save:
                        result = social._assess(task, [], pkg, 1080, 2400, "local", {})
                        self.assertEqual(result, expected)
                        self.assertEqual(save.call_count, int(expected == "saved"))

    def test_douyin_caption_only_and_promotion_veto(self):
        pkg = social.APP_PACKAGE_MAP["抖音"]
        adapter = social.get_adapter(pkg)
        task = route(Utterance(A)).social
        for marker, expected in [("广告", "skip_ad"), ("直播中", "skip_live"), ("", "skip_relevance")]:
            nodes = parse(f'<hierarchy><node package="{pkg}" text="旅行日记" resource-id="{pkg}:id/desc" '
                          f'bounds="[0,1400][600,1640]"/><node package="{pkg}" text="端侧大模型{marker}" '
                          'bounds="[0,1700][610,1880]"/></hierarchy>')
            self.assertEqual(social._social_item(adapter, nodes, 1080, 2400).caption, "旅行日记")
            with patch.object(social, "judge_content_llm", return_value=(True, "", 1)) as model, \
                    patch.object(social, "save_current_item") as save:
                self.assertEqual(social._assess(task, nodes, pkg, 1080, 2400, "local", {}), expected)
                self.assertEqual(model.call_count, int(not marker))
                save.assert_not_called()

    def test_xhs_dark_star_requires_outline_and_empty_core(self):
        icon = Mock()
        vertices = {(54, 46), (65, 62), (85, 69), (72, 85), (75, 106),
                    (54, 99), (34, 106), (36, 85), (23, 69), (44, 63)}
        icon.getpixel.side_effect = lambda xy: (220, 220, 220) if xy in vertices else (28, 28, 28)
        self.assertEqual(social._star_pixels(icon), "unsaved")
        vertices.remove((54, 46))
        self.assertEqual(social._star_pixels(icon), "unknown")
        for color in ((0, 0, 0), (255, 192, 0), (255, 255, 255)):
            icon.getpixel.side_effect = lambda xy: color
            self.assertEqual(social._star_pixels(icon), "unknown")

    def test_xhs_visual_before_native_after(self):
        pkg = social.APP_PACKAGE_MAP["小红书"]
        def screen(label):
            return parse(f'<hierarchy><node package="{pkg}" text="端侧大模型部署" bounds="[30,900][800,1400]"/>'
                         f'<node package="{pkg}" class="android.widget.Button" content-desc="{label}" '
                         'clickable="true" enabled="true" bounds="[682,2202][869,2356]"/></hierarchy>')
        before, after = screen("收藏 93"), screen("已收藏 94")
        task = route(Utterance(B)).social
        token = social._SESSION.set((lambda: False, {"actions": 0}))
        try:
            for star, final, expected, clicks in [
                ("unknown", after, "save_state_unknown", 0), ("unsaved", after, "saved", 1),
                ("unsaved", before, "save_unconfirmed", 1),
            ]:
                with patch.object(social, "_xhs_star_state", return_value=star), \
                        patch.object(social, "_dump_tree", return_value="xml"), \
                        patch.object(social, "parse", side_effect=[before, before, final, final, final]), \
                        patch.object(social, "_click_node", return_value=(True, "ok")) as click, \
                        patch.object(social, "judge_content_llm", return_value=(True, "ok", 1)), \
                        patch.object(social.time, "sleep"):
                    row = {}
                    self.assertEqual(social._assess(task, before, pkg, 1080, 2400, "local", row), expected)
                    self.assertEqual(click.call_count, clicks)
                    if expected == "saved":
                        self.assertEqual((row["before"], row["after"]), ("unsaved", "saved"))
        finally:
            social._SESSION.reset(token)

    def test_social_recording_plan_slots(self):
        from tools.record_asr import prompts
        from tools.bench_asr_commands import score
        rows = prompts(social=True)
        self.assertEqual(len(rows), 5)
        for item in rows:
            outcome = score(item["text"], item["goal"])
            self.assertTrue(outcome["intent"], item["id"])
            self.assertFalse(outcome["clicked"])
        self.assertFalse(score(rows[0]["text"], rows[1]["goal"])["intent"])


class TestRecordedSocial(unittest.TestCase):
    def test_asr_repairs_only_complete_technical_topics(self):
        for text, topic in (("抖音刷一条端测视觉模型视频相关的帮我收藏", "端侧视觉模型"),
                            ("去小红书搜端测大模型点进相关笔记收藏并返回", "端侧大模型")):
            self.assertEqual(route(Utterance(text, "asr")).social.topic, topic)
            self.assertIn("端测", route(Utterance(text)).social.topic)
        self.assertEqual(route(Utterance("小红书搜端测大模型性能", "asr")).social.topic, "端测大模型性能")

    def test_corrupted_withdrawals_fail_closed(self):
        executor = Mock()
        for text in ("打开抖音刷五条视频看看听看", "小红书搜专测大模型您收藏",
                     "小红书搜端测大模型被收藏", "抖音刷一条观客视觉模型视频相关的帮我收藏",
                     "打开抖音 shop 五条视频", "小红书搜端测大模型别收藏"):
            result = hybrid.run(Utterance(text, "asr"), social_executor=executor)
            self.assertEqual(result["actions"], 0)
            self.assertNotEqual(result["status"], "ready")
        executor.assert_not_called()

    def test_verify_existing_never_toggles(self):
        task = route(Utterance(A)).social
        pkg = social.APP_PACKAGE_MAP["抖音"]
        for label, expected in (("已选中，收藏10，按钮", "saved"), ("未选中，收藏10，按钮", "unsaved"),
                                ("收藏10", "unknown")):
            nodes = parse(f'<hierarchy><node package="{pkg}" text="AI部署" bounds="[0,1700][800,1900]"/>'
                          f'<node package="{pkg}" content-desc="{label}" clickable="true" enabled="true" '
                          'bounds="[910,1550][1080,1750]"/></hierarchy>')
            with patch.object(social, "judge_content_llm", return_value=(True, "", 1)), \
                    patch.object(social, "save_current_item") as toggle:
                row = {}
                social._assess(task, nodes, pkg, 1080, 2400, "local", row, verify_existing=True)
                self.assertEqual(row["favorite_state"], expected)
                toggle.assert_not_called()

    def test_external_manifest_uses_exact_plan(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from tools.bench_asr_commands import social_cases, score
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "social_tts_example"
            folder.mkdir()
            audio = folder / "01.wav"
            audio.write_bytes(b"pcm")
            row = dict(text="打开抖音刷五条视频", goal="social", file=audio.name,
                       sha256=hashlib.sha256(audio.read_bytes()).hexdigest())
            (folder / "manifest.jsonl").write_text(json.dumps(row), encoding="utf8")
            _, ref, plan, _ = next(social_cases(Path(tmp)))
            self.assertTrue(score(ref, plan)["intent"])
            self.assertTrue(score("打开抖音刷两条视频", plan)["wrong_plan"])
            self.assertTrue(score(A, plan)["wrong_save"])
            audio.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                list(social_cases(Path(tmp)))
