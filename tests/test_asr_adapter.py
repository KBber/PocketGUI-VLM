"""No ASR weights, microphone or device required."""
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from asr_adapter import ASRSession, AudioFileASR, MockASR, SenseVoice, Transcript
import hybrid_agent as agent


class TestASR(unittest.TestCase):
    def test_only_first_final_reaches_hybrid(self):
        callback = Mock(return_value={"status": "ok"})
        session = ASRSession(callback)
        source = MockASR([Transcript("打开秒表", False), Transcript("别打开秒表", True),
                          Transcript("打开秒表", True)])
        self.assertEqual([session.push(e)["status"] for e in source], ["pending", "ok", "reject"])
        callback.assert_called_once_with("别打开秒表")

    def test_partial_never_calls_router_or_bridge(self):
        with patch("hybrid_agent.run") as run:
            result = agent.run_voice(b"pcm", lambda _: ("打开时钟", False))
            self.assertEqual(result["status"], "pending")
            run.assert_not_called()
        with (patch.object(sys, "argv", ["agent", "--asr-text", "打开秒表", "--partial", "--live-a11y"]),
              patch("hybrid_agent.live_a11y_bridge") as bridge, patch("hybrid_agent.route") as route,
              patch("sys.stdout", new_callable=io.StringIO)):
            self.assertEqual(agent.main(), 2)
            bridge.assert_not_called()
            route.assert_not_called()

    def test_invalid_flag_and_empty_final(self):
        callback = Mock()
        for text, flag, status in (("打开时钟", "false", "reject"), ("  ", True, "clarify")):
            self.assertEqual(ASRSession(callback).push(Transcript(text, flag))["status"], status)
        callback.assert_not_called()

    def test_spoken_pause_typo_refusal_and_clarification(self):
        for text, expected in (("嗯，帮我打开……嗯，时中里的秒标吧", "ok"),
                               ("别打开秒标", "cancelled"), ("打开，秒表，然后转账", "reject"),
                               ("帮我打开那个", "clarify"), ("切换深色模式", "clarify")):
            sim = agent.ClockReplay()
            with self.subTest(text=text), patch("task_agent.time.sleep"):
                out = agent.run_voice(b"pcm", lambda _: (text, True), sim.bridge())
                self.assertEqual(out["status"], expected)
                self.assertEqual(len(sim.clicks), 2 if expected == "ok" else 0)

    def wav(self, pcm, rate=16000):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "test.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", ""))
            out.writeframes(pcm)
        return path

    def test_file_decodes_entire_command_once(self):
        pcm = b"ab" + bytes(32000) + b"cd"
        path = self.wav(pcm)
        with (patch.object(sys, "argv", ["agent", "--audio-file", str(path), "--asr-model-dir",
                                         str(path.parent), "--replay-clock"]),
              patch("asr_adapter.SenseVoice") as factory, patch("sys.stdout", new_callable=io.StringIO) as out):
            factory.return_value.return_value = "打开秒标"
            self.assertEqual(agent.main(), 0)
            self.assertEqual(json.loads(out.getvalue())["verified"], ["clock", "stopwatch"])
            factory.return_value.assert_called_once_with(pcm)

    def test_silence_bad_rate_truncation_and_duration(self):
        decode = Mock()
        adapter = AudioFileASR(decode)
        self.assertEqual(adapter.recognize(self.wav(bytes(16))).text, "")
        short = self.wav(b"abcd")
        short.write_bytes(short.read_bytes()[:-2])
        for path in (short, self.wav(b"ab", 8000), self.wav(b""), self.wav(bytes(960002))):
            with self.assertRaises(ValueError):
                adapter.recognize(path)
        decode.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional NumPy dependency")
    def test_local_decoder_normalizes_and_reuses_model_with_new_stream(self):
        # Load native NumPy before patch.dict restores sys.modules on exit.
        import numpy  # noqa: F401
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            for name in ("tokens.txt", "model.int8.onnx"):
                (model / name).touch()
            module = Mock()
            factory = module.OfflineRecognizer.from_sense_voice
            engine = factory.return_value
            streams = [Mock(), Mock()]
            for stream in streams:
                stream.result.text = "打开秒表"
            engine.create_stream.side_effect = streams
            with patch.dict(sys.modules, {"sherpa_onnx": module}):
                decode = SenseVoice(model)
                for stream in streams:
                    self.assertEqual(decode(bytes([0, 128, 0, 64])), "打开秒表")
                    rate, samples = stream.accept_waveform.call_args.args
                    self.assertEqual(rate, 16000)
                    self.assertEqual(samples.tolist(), [-1.0, 0.5])
                    engine.decode_stream.assert_called_with(stream)
            factory.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["provider"], "cpu")

    def test_missing_weights_no_fallback(self):
        path = self.wav(b"ab")
        with (patch.object(sys, "argv", ["agent", "--audio-file", str(path), "--asr-model-dir", str(path.parent)]),
              patch("hybrid_agent.run") as run, patch("sys.stdout", new_callable=io.StringIO) as out):
            self.assertEqual(agent.main(), 2)
            self.assertEqual(json.loads(out.getvalue())["reason"], "asr_unavailable")
            run.assert_not_called()
