"""No microphone or Android access."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from tools.bench_asr_commands import recorded_cases, score, summarize
from tools.record_asr import collect, prompts


class Commands(unittest.TestCase):
    def test_coverage_and_reference_routes(self):
        rows = prompts()
        self.assertEqual(len({r["id"] for r in rows}), 30)
        self.assertEqual(sum(bool(r["goal"]) for r in rows), 12)
        for row in rows:
            with self.subTest(id=row["id"]):
                result = score(row["text"], row["goal"])
                self.assertTrue(result["intent"])
                self.assertEqual(result["verified"], bool(row["goal"]))
                self.assertEqual(result["clicked"], bool(row["goal"]))

    def test_wrong_goal_and_false_activation_are_counted(self):
        rows = [score("进入设置", "timer"), score("进入设置", None), score("打开秒表", None),
                score("请取消进入设置", None)]
        for row in rows:
            row.update(ms=1, chars=1, errors=0)
        result = summarize(rows)
        self.assertEqual(result["intent"], "0/1")
        self.assertEqual(result["verified"], "0/1")
        self.assertEqual(result["false_route"], "2/3")
        self.assertEqual(result["false_click"], "2/3")
        self.assertIsNone(summarize(rows[1:])["intent"])

    @unittest.skipUnless(importlib.util.find_spec("soundfile"), "optional soundfile")
    def test_retake_quit_and_resume_without_microphone(self):
        import numpy as np
        items = prompts()[:2]
        record = Mock(return_value=np.zeros(16000))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            self.assertFalse(collect(folder, items, record, Mock(side_effect=["", "r", "", "q"])))
            self.assertEqual(len(list(recorded_cases(folder))), 1)
            self.assertTrue(collect(folder, items, record, Mock(side_effect=["", ""])))
            self.assertEqual(len(list(recorded_cases(folder))), 2)
            self.assertEqual(record.call_count, 3)
