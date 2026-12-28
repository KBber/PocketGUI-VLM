from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from asr_adapter import Transcript
from hybrid_agent import run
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
        for seq, text in enumerate(("换成关注作者相关的", "改成十一条"), 2):
            self.assertEqual(c.submit(final(text), seq), "clarify")
        self.assertFalse(ticket())
        c.submit(final("改成三条"), 5)
        executor = Mock(return_value={"status": "ok"})
        c.execute(c.version, executor)
        self.assertEqual(executor.call_args.args[0].limit, 2)

    def test_unclear_withdrawal_suspends_and_drops_permission(self):
        for tail in ("打开抖音刷五条视频看看听看", "小红书搜端测大模型您收藏"):
            with self.subTest(tail=tail):
                c = SocialControl()
                c.submit(final(START), 1)
                old = Ticket(c)
                self.assertEqual(c.submit(Utterance(tail, "asr", False), 2), "pending")
                self.assertFalse(old())
                self.assertEqual(c.submit(final(tail), 2), "clarify")
                self.assertTrue(old())
                self.assertEqual(c.snapshot()["allowed"], ())
                self.assertEqual(c.submit(final("继续"), 3), "running")
                self.assertIn("save", c.snapshot()["forbidden"])
                self.assertTrue(old())

    def test_finished_and_cancelled_tickets_block_delayed_calls(self):
        for command in (None, "暂停", "算了", "别，收藏了"):
            with self.subTest(command=command):
                c = SocialControl()
                old = []

                def executor(plan, cancelled):
                    old.append(cancelled)
                    if command:
                        c.accept(final(command))
                    return {"status": "ok", "actions": 1}

                result = run(final(START), social_executor=executor, control=c)
                self.assertEqual(result["status"], "cancelled" if command else "ok")
                self.assertEqual(result["actions"], 1)
                self.assertNotIn("save", c.snapshot()["allowed"])
                bridge = Mock()
                token = social._SESSION.set((old[0], {"actions": 0}))
                try:
                    with self.assertRaisesRegex(social.SocialStop, "cancelled"):
                        social._dispatch_action(bridge.favorite)
                    bridge.favorite.assert_not_called()
                finally:
                    social._SESSION.reset(token)

    def test_single_claim_and_monotone_progress(self):
        c = SocialControl()
        c.submit(final(START), 1)

        def execute(plan, cancelled):
            cancelled.progress(2)
            cancelled.progress(1)
            self.assertEqual(c.completed, 2)
            self.assertIsNone(c.execute(c.version, self.fail))
            return {"status": "ok"}

        c.execute(c.version, execute)
        self.assertEqual(c.snapshot()["allowed"], ())
        self.assertIsNone(c.execute(c.version, self.fail))

    def test_control_script_with_mock_decoder(self):
        path = Path(__file__).resolve().parents[1] / "tools/minimax_controls.jsonl"
        texts = [json.loads(line)["text"] for line in path.read_text(encoding="utf8").splitlines()]
        events = [Transcript("算了", False)] + [Transcript(t, True) for t in texts]
        output = []
        decoder = Mock(side_effect=events)
        with patch("voice_mic.segments", return_value=[b"mock"] * len(events)):
            listen([], decoder, SocialControl(), None, lambda line: output.append(json.loads(line)))
        self.assertEqual([r["status"] for r in output], [
            "running", "running", "running", "paused", "running",
            "running", "running", "clarify", "cancelled", "clarify"])
        tasks = [r["task"] for r in output]
        self.assertEqual([t["version"] for t in tasks], [1, 2, 3, 4, 5, 6, 7, 7, 8, 8])
        self.assertEqual(tasks[1]["topic"], "机器人")
        self.assertEqual(tasks[2]["count"], 3)
        self.assertEqual([i for i, t in enumerate(tasks, 1) if "save" in t["allowed"]], [6])
        self.assertTrue(tasks[-1]["cancelled"])

    def test_listener_does_not_enqueue_a_later_revision(self):
        c = SocialControl()
        finished = Event()
        executor = Mock(return_value={"status": "ok"})

        def emit(line):
            c.submit(final("改成三条"), 2)

        def source():
            yield b"mock"
            self.assertTrue(finished.wait(2))

        original = c.execute

        def observe(version, worker):
            try:
                return original(version, worker)
            finally:
                finished.set()

        with patch.object(c, "execute", observe), patch("voice_mic.segments", return_value=source()):
            listen([], Mock(return_value=START), c, executor, emit)
        executor.assert_not_called()

    def test_listener_interrupts_in_flight_work(self):
        c = SocialControl()
        started, release, resumed = Event(), Event(), Event()
        bridge = Mock()
        calls, messages = [], []

        def worker(plan, cancelled):
            calls.append((plan.limit, plan.save))
            if plan.save:
                cancelled.progress(1)
                started.set()
                if not release.wait(2):
                    raise TimeoutError
                token = social._SESSION.set((cancelled, {"actions": 0}))
                try:
                    social._dispatch_action(bridge.favorite)
                except social.SocialStop:
                    return {"status": "cancelled"}
                finally:
                    social._SESSION.reset(token)
            else:
                resumed.set()
            return {"status": "ok"}

        def turns():
            yield b"start"
            self.assertTrue(started.wait(2))
            yield b"revoke"
            yield b"pause"
            self.assertTrue(c.stopped.is_set())
            yield b"resume"
            release.set()
            self.assertTrue(resumed.wait(2))

        decode = Mock(side_effect=[START, "别收藏了", "暂停", "继续"])
        with patch("voice_mic.segments", return_value=turns()):
            listen([], decode, c, worker, lambda line: messages.append(json.loads(line)))
        self.assertEqual(calls, [(5, True), (4, False)])
        bridge.favorite.assert_not_called()
        self.assertNotIn("execution_failed", [m["status"] for m in messages])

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
