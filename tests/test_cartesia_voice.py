"""Protocol and controller tests only. No models, network, devices or real keys."""
import io
import json
import sys
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cartesia_voice as cv
import hybrid_agent
from hybrid_intent import Utterance
from voice_control import Ticket


def event(kind, text=""):
    return json.dumps({"type": kind, "transcript": text, "request_id": "same-connection"})


def utterances(*texts):
    for text in texts:
        yield event("turn.start")
        yield event("turn.end", text)


class NormalClose(Exception):
    pass


class CartesiaTests(TestCase):
    def test_mic_notices_follow_connection_and_first_frame(self):
        ws = Mock()
        ws.recv.side_effect = [event("connected"), event("turn.start"),
                               event("turn.end", "暂停"), TimeoutError(), NormalClose()]
        with patch("sys.stderr", new_callable=io.StringIO) as err:
            messages = cv.receive(ws, [b"mock"], NormalClose, mic=True)
            result = list(cv.turns(messages, Mock(), mic=True))
        self.assertEqual(result, [cv.Transcript("暂停", True)])
        self.assertIn("已连接", err.getvalue())
        self.assertIn("麦克风已开启", err.getvalue())
        self.assertIn("检测到说话", err.getvalue())
        self.assertNotIn("暂停", err.getvalue())

    def test_denied_handshake_never_reads_audio_or_echoes_details(self):
        ws, frames = Mock(), Mock()
        ws.recv.return_value = json.dumps({"type": "error", "status_code": 401, "message": "private"})
        with self.assertRaises(cv.SpeechServiceError) as caught:
            list(cv.receive(ws, frames, NormalClose, mic=True))
        self.assertEqual(caught.exception.status, 401)
        self.assertNotIn("private", str(caught.exception))
        ws.send.assert_not_called()

    def test_final_only_and_interrupt(self):
        stop = Mock()
        events = [event("turn.start"), event("turn.update", "继续"),
                  event("turn.eager_end", "抖音刷两条视频"), event("turn.resume"),
                  event("turn.end", "算了"), event("turn.end", "继续"),
                  *utterances("", "暂停")]
        actual = list(cv.turns(events, stop))
        self.assertEqual(actual, [cv.Transcript("算了", True), cv.Transcript("暂停", True)])
        self.assertEqual(stop.call_count, 3)

    def test_broken_stream_invalidates_pending_action(self):
        c = cv.SocialControl()
        started = Event()
        old = []
        def worker(plan, cancelled):
            old.append(cancelled)
            started.set()
            if not c.stopped.wait(2):
                return {"status": "timeout"}
            return {"status": "ok"}

        def stream():
            yield from utterances("抖音刷三条机器人视频相关的帮我收藏")
            self.assertTrue(started.wait(2))
            yield event("error", "must not echo provider details")

        output = []
        with self.assertRaisesRegex(RuntimeError, "^unexpected STT event$"):
            cv.listen_events(cv.turns(stream(), Mock()), c, worker, output.append)
        self.assertTrue(old[0]())
        self.assertEqual(c.snapshot()["allowed"], ())
        self.assertEqual(len(output), 1)

    def test_pause_edit_resume_without_save(self):
        c = cv.SocialControl()
        def send(text):
            return c.submit(Utterance(text, "asr"), c.last + 1)

        send("抖音刷三条足球视频相关的帮我收藏")
        old = Ticket(c)
        self.assertEqual(send("等一下"), "paused")
        self.assertEqual(send("换成机器人相关的，先别收藏。"), "paused")
        self.assertEqual(send("继续，改成五条。"), "running")
        self.assertEqual((c.plan.topic, c.plan.limit, c.plan.save), ("机器人", 5, False))
        self.assertTrue(old())
        self.assertEqual(send("算了"), "cancelled")
        self.assertEqual(send("继续，改成五条"), "clarify")
        self.assertTrue(c.stopped.is_set())

    def test_invalid_change_cannot_retain_permission(self):
        c = cv.SocialControl()
        c.accept(Utterance("抖音刷三条足球视频相关的帮我收藏", "asr"))
        status = c.accept(Utterance("换成私信作者相关的，先别收藏", "asr"))
        self.assertEqual(status, "clarify")
        self.assertTrue(c.stopped.is_set())
        self.assertFalse(c.plan.save)

    def test_feedback_whitelists_and_drops_late_answers(self):
        log, speaker = io.StringIO(), Mock()
        feedback = cv.Feedback(log, speaker)
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            cv.listen_events(cv.turns(utterances("小红书搜秘密主题", "停下"), feedback.interrupt),
                             cv.SocialControl(), None, feedback)
            feedback(json.dumps({"status": "ok", "version": 1}))
        self.assertNotIn("秘密", out.getvalue() + log.getvalue() + str(speaker.mock_calls))
        self.assertEqual(len(log.getvalue().splitlines()), 2)
        self.assertEqual(speaker.say.call_count, 2)
        self.assertFalse(json.loads(log.getvalue().splitlines()[0])["training_eligible"])

    def test_tts_and_barge_in(self):
        with patch.object(cv, "HTTPSConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.getheader.return_value = "application/octet-stream"
            response.read.return_value = b"\0\0"
            self.assertEqual(cv.synthesize("fake", "voice", "已暂停"), b"\0\0")
            method, path, body, headers = http.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/tts/bytes"))
            self.assertEqual(headers["Authorization"], "Bearer fake")
            self.assertEqual(json.loads(body)["voice"], "voice")
        output = Mock()
        speaker = cv.Speaker("fake", "voice", output, Mock())
        def late(*args):
            speaker.interrupt()
            return b"\0\0"
        with patch.object(cv, "synthesize", late):
            speaker._play("已暂停", speaker.cancel)
        output.assert_not_called()

    def test_wav_cli_mock_transport(self):
        ws = Mock()
        ws.recv.side_effect = [event("connected"), event("turn.start"), TimeoutError(),
                               event("turn.end", "抖音刷五条视频"), NormalClose()]
        connect = Mock()
        connect.return_value.__enter__ = Mock(return_value=ws)
        connect.return_value.__exit__ = Mock(return_value=False)
        modules = {"websockets.sync.client": SimpleNamespace(connect=connect),
                   "websockets.exceptions": SimpleNamespace(ConnectionClosedOK=NormalClose)}
        argv = ["hybrid_agent.py", "--audio-file", "mock.wav", "--asr-provider", "cartesia"]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv), \
                patch.dict(cv.os.environ, {"CARTESIA_API_KEY": "fake"}), \
                patch.object(cv.wave, "open") as wav, patch.object(cv.time, "sleep"), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            stream = wav.return_value.__enter__.return_value
            stream.getnframes.return_value = 1280
            stream.getnchannels.return_value = 1
            stream.getframerate.return_value = 16000
            stream.getsampwidth.return_value = 2
            stream.readframes.return_value = bytes(2560)
            self.assertEqual(hybrid_agent.main(), 0)
        self.assertEqual(json.loads(out.getvalue())["count"], 5)
        self.assertNotIn("fake", connect.call_args.args[0])
        self.assertEqual(connect.call_args.kwargs["additional_headers"]["X-API-Key"], "fake")
        self.assertEqual(ws.send.call_args_list[0].args[0], bytes(2560))
        self.assertEqual(json.loads(ws.send.call_args.args[0]), {"type": "close"})

    def test_cli_offline_and_replay_guards(self):
        for flags in (["--audio-file", "mock.wav", "--live-a11y"], ["--mic", "--dry-run"], ["--mic", "--reply-wav"],
                      ["--mic", "--use-llm"], ["--instruction", "暂停"]):
            with patch.object(sys, "argv", ["hybrid_agent.py", "--asr-provider", "cartesia", *flags]), \
                    patch("sys.stderr", io.StringIO()), patch.object(cv, "run_cartesia") as call:
                with self.assertRaises(SystemExit):
                    hybrid_agent.main()
                call.assert_not_called()

    def test_headless_reply_uses_only_fixed_prompt(self):
        feedback = cv.Feedback()
        with patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()), \
                patch.object(cv, "LOG_DIR"), patch.object(cv.wave, "open") as writer, \
                patch.object(cv, "synthesize", return_value=b"mock") as stub:
            cv.listen_events(cv.turns(utterances("抖音刷三条机器人视频相关的帮我收藏", "别收藏了"),
                                       feedback.interrupt), cv.SocialControl(), None, feedback)
            cv.export_reply("fake", "voice", feedback.reply)
            stub.assert_called_once_with("fake", "voice", "已关闭收藏权限。")
            writer.return_value.__enter__.return_value.writeframes.assert_called_once_with(b"mock")

    def test_no_key_no_audio(self):
        with patch.dict(cv.os.environ, {"CARTESIA_API_KEY": ""}), patch("sys.stderr", io.StringIO()), \
                patch.object(cv, "mic_frames") as capture:
            self.assertEqual(cv.run_cartesia(SimpleNamespace(mic=True)), 2)
            capture.assert_not_called()

    def test_missing_voice_prevents_upload(self):
        args = SimpleNamespace(speak=False, reply_wav=True)
        with patch.dict(cv.os.environ, {"CARTESIA_API_KEY": "fake", "CARTESIA_VOICE_ID": ""}), \
                patch("sys.stderr", io.StringIO()), patch.object(cv.wave, "open") as wav:
            self.assertEqual(cv.run_cartesia(args), 2)
            wav.assert_not_called()
