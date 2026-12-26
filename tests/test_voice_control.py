from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from hybrid_intent import route, Utterance
import social_agent as social
from tools.bench_asr_commands import V2
from voice_control import SocialControl, Ticket
from voice_mic import listen

START = "抖音刷五条机器人视频相关的帮我收藏"


def final(text):
    return Utterance(text, "asr")


class VoiceTests(TestCase):
    def test_manifest(self):
        for text, ref in V2.items():
            intent = route(final(text))
            self.assertEqual(intent.status, {"stop": "cancelled", "risk": "reject",
                                             "plan": "ready"}[ref["kind"]], text)
            if ref["goal"]:
                self.assertEqual(asdict(intent.social), ref["goal"])

    def test_interleavings(self):
        for command in ("停下", "暂停", "算了", "别收藏了", "换成机器人相关的", "改成三条",
                        "打开抖音刷五条视频"):
            with self.subTest(command=command), ThreadPoolExecutor(1) as pool:
                c = SocialControl()
                self.assertEqual(c.submit(final(START), 1), "running")
                ready, release = Event(), Event()
                bridge = Mock()
                report = {"actions": 0}

                def execute(plan, cancelled):
                    token = social._SESSION.set((cancelled, report))
                    try:
                        social._dispatch_action(bridge.scroll)
                        ready.set()
                        self.assertTrue(release.wait(3))
                        # A late positive model response cannot authorize the old click.
                        with self.assertRaisesRegex(social.SocialStop, "cancelled"):
                            social._dispatch_action(bridge.favorite)
                        with self.assertRaises(social.SocialStop):
                            social._dispatch_action(bridge.scroll)
                        return {"status": "ok"}
                    finally:
                        social._SESSION.reset(token)

                future = pool.submit(c.execute, c.version, execute)
                self.assertTrue(ready.wait(3))
                c.submit(final(command), 2)
                if command in ("停下", "暂停"):
                    self.assertTrue(c.stopped.is_set())
                    self.assertEqual(c.submit(final("继续"), 3), "running")
                if command == "算了":
                    self.assertEqual(c.submit(final("继续"), 3), "clarify")
                    self.assertEqual(c.submit(final("小红书搜机器人"), 4), "running")
                if command in ("别收藏了", "换成机器人相关的"):
                    self.assertIn("save", c.snapshot()["forbidden"])
                if command == "改成三条":
                    self.assertEqual(c.snapshot()["count"], 3)
                release.set()
                self.assertIsNone(future.result())
                self.assertEqual(report["actions"], 1)
                bridge.favorite.assert_not_called()
                bridge.scroll.assert_called_once()

    def test_duplicates_noise_and_remaining(self):
        c = SocialControl(verify_existing=True)
        self.assertEqual(c.submit(Utterance(START, "asr", False), 1), "pending")
        c.submit(final(START), 1)
        self.assertIn("save", c.snapshot()["forbidden"])
        ticket = Ticket(c)
        ticket.progress(1)
        self.assertEqual(c.submit(final(START), 1), "duplicate")
        for seq, text in enumerate(("打开抖音刷五条视频看看听看", "换成关注作者相关的", "改成十一条"), 2):
            self.assertEqual(c.submit(final(text), seq), "clarify")
        self.assertFalse(ticket())
        c.submit(final("改成三条"), 5)
        executor = Mock(return_value={"status": "ok"})
        c.execute(c.version, executor)
        self.assertEqual(executor.call_args.args[0].limit, 2)

    def test_late_model(self):
        c = SocialControl()
        c.submit(final(START), 1)
        started, release = Event(), Event()
        click = Mock()

        def model(*args):
            started.set()
            self.assertTrue(release.wait(3))
            return True, "yes", 12

        def execute(plan, cancelled):
            token = social._SESSION.set((cancelled, {"actions": 0}))
            try:
                if social._relevance("机器人", plan.topic, "mock", {}):
                    social._dispatch_action(click)
            finally:
                social._SESSION.reset(token)

        with patch.object(social, "judge_content_llm", model), ThreadPoolExecutor(1) as pool:
            future = pool.submit(c.execute, c.version, execute)
            self.assertTrue(started.wait(3))
            c.submit(final("算了"), 2)
            release.set()
            with self.assertRaises(social.SocialStop):
                future.result()
            click.assert_not_called()

    def test_continuous_pcm(self):
        quiet = bytes(640)
        turn = [quiet] * 10 + [bytes([0, 12]) * 320] * 18 + [quiet] * 95
        decoder = Mock(side_effect=[START, "别收藏了", "暂停", "继续", "算了"])
        control = SocialControl()
        output = []
        listen(turn * 5, decoder, control, None, output.append)
        self.assertEqual(decoder.call_count, 5)
        self.assertEqual(len(output), 5)
        self.assertTrue(control.snapshot()["cancelled"])
        self.assertIn("save", control.snapshot()["forbidden"])
