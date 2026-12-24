"""Offline checks for the ASR metrics and the isolated settings replay."""
import unittest

from hybrid_agent import run
from hybrid_intent import Utterance
from tools.bench_asr import SettingsReplay, distance, normalize, stats


class BenchASRTests(unittest.TestCase):
    def test_cer_ignores_punctuation_but_keeps_negation_and_homophones(self):
        self.assertEqual(normalize("嗯，ＡＢＣ １２。"), "嗯abc12")
        self.assertEqual(distance("不要打开", "打开"), 2)
        self.assertEqual(distance("设置", "设制"), 1)
        self.assertEqual(distance("", "设置"), 2)

    def test_warm_percentiles(self):
        self.assertIsNone(stats([]))
        self.assertEqual(stats(list(range(10))), {"p50": 4.5, "p90": 8})

    def test_settings_replay_needs_verified_transition(self):
        sim = SettingsReplay()
        for text, expected in [("别进入设置", "cancelled"), ("进入设置", "ok"), ("进入设置", "ok")]:
            result = run(Utterance(text, "asr"), sim.bridge(), poll_interval=0)
            self.assertEqual(result["status"], expected)
        self.assertEqual(len(sim.clicks), 1)
        self.assertIn("settings", result["verified"])
