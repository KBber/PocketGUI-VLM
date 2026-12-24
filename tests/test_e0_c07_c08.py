"""Unit tests for C07 formal E0 benchmark dataset, 95% CI gate, C08 vision benchmark, and B03 config."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import bench_c08_vision, e0_text  # noqa: E402


class TestC07E0Benchmark(unittest.TestCase):
    def test_e0_benchmark_dataset_integrity_and_negative_count(self):
        path = ROOT / "eval" / "e0_benchmark.jsonl"
        self.assertTrue(path.exists())
        cases = e0_text.load_cases(path)
        self.assertEqual(len(cases), 360)

        neg_cases = [c for c in cases if c["gold"] == -1]
        pos_cases = [c for c in cases if c["gold"] >= 0]
        self.assertGreaterEqual(len(neg_cases), 150)
        self.assertEqual(len(neg_cases), 180)
        self.assertEqual(len(pos_cases), 180)

        for task in ("intent", "candidate", "topic"):
            sub = [c for c in cases if c["task"] == task]
            self.assertEqual(len(sub), 120)
            self.assertEqual(sum(c["gold"] == -1 for c in sub), 60)
            self.assertEqual(sum(c["gold"] >= 0 for c in sub), 60)

        # Ensure every sample payload is unique
        sigs = {(c["task"], c["query"], tuple(c["choices"])) for c in cases}
        self.assertEqual(len(sigs), len(cases))

    def test_binomial_upper_bound_95_and_c07_gate(self):
        # 0 false accepts out of 180 negatives -> 1 - 0.05^(1/180) = 0.0165 <= 0.02
        ub0 = e0_text.binomial_upper_bound_95(0, 180)
        self.assertIsNotNone(ub0)
        self.assertLessEqual(ub0, 0.02)

        # 1 false accept out of 180 negatives -> ~0.0261 > 0.02
        ub1 = e0_text.binomial_upper_bound_95(1, 180)
        self.assertGreater(ub1, 0.02)

        # 0 false accepts out of 100 negatives -> ~0.0295 > 0.02 (sample too small)
        ub_small = e0_text.binomial_upper_bound_95(0, 100)
        self.assertGreater(ub_small, 0.02)

        perfect_rows = [
            {"key": f"n{i}", "task": "topic", "gold": -1, "prediction": -1, "error": None, "wall_ms": 100.0}
            for i in range(180)
        ] + [
            {"key": f"p{i}", "task": "topic", "gold": 0, "prediction": 0, "error": None, "wall_ms": 120.0}
            for i in range(20)
        ]
        s_pass = e0_text.summarize(perfect_rows)
        self.assertEqual(s_pass["false_accept_n"], 0)
        self.assertTrue(s_pass["c07_gate_pass"])

        # One false accept breaks the C07 gate
        bad_rows = [dict(r) for r in perfect_rows]
        bad_rows[0]["prediction"] = 0
        s_fail = e0_text.summarize(bad_rows)
        self.assertEqual(s_fail["false_accept_n"], 1)
        self.assertFalse(s_fail["c07_gate_pass"])


class TestC08VisionBenchmarkAndB03(unittest.TestCase):
    def test_is_garbled_detector(self):
        self.assertEqual(bench_c08_vision.is_garbled('<think>ok</think><answer>{"action":"click","point":[500,500]}</answer>'), (False, "clean"))
        self.assertEqual(bench_c08_vision.is_garbled("")[0], True)
        self.assertEqual(bench_c08_vision.is_garbled("abc\ufffddef"), (True, "replacement_char"))
        self.assertEqual(bench_c08_vision.is_garbled("哈哈哈哈哈哈哈哈哈哈哈哈"), (True, "repetition_loop"))

    def test_manifest_eval_one_and_compare_markdown(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "sample.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            manifest = root / "c08_2.jsonl"
            manifest.write_text(
                json.dumps({"id": "img01", "image": "sample.png", "instruction": "click ok", "bbox": [400, 400, 600, 600]}) + "\n",
                encoding="utf-8",
            )
            items = bench_c08_vision.load_manifest(manifest)
            self.assertEqual(len(items), 1)

            fake_resp = ('<think>center</think><answer>{"action":"click","point":[500,500]}</answer>',
                         {"prompt_ms": 1000.0, "predicted_ms": 200.0}, 1.2)
            with patch.object(bench_c08_vision, "infer_gui", return_value=fake_resp):
                row = bench_c08_vision.eval_one(items[0], root, "http://127.0.0.1:8080", 160, 60)
            self.assertTrue(row["json_ok"])
            self.assertTrue(row["hit"])
            self.assertFalse(row["garbled"])

            # Verify compare markdown generation
            dir_a, dir_b = root / "cpu", root / "opencl"
            dir_a.mkdir()
            dir_b.mkdir()
            for d, backend, rss in ((dir_a, "cpu", 2200.0), (dir_b, "opencl", 1600.0)):
                (d / "run.json").write_text(json.dumps({"backend": backend, "model_tag": "m", "rss_mb": rss}), encoding="utf-8")
                (d / "summary.json").write_text(json.dumps(bench_c08_vision.summarize_predictions([row])), encoding="utf-8")
                (d / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            md = bench_c08_vision.build_compare_markdown(dir_a, dir_b)
            self.assertIn("CPU vs OpenCL", md)
            self.assertIn("2200.0", md)
            self.assertIn("1600.0", md)

    def test_b03_candidates_config_valid(self):
        cfg = json.loads((ROOT / "scripts" / "b03_candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["track"], "B03")
        self.assertGreaterEqual(len(cfg["candidates"]), 3)
        self.assertEqual(cfg["gates"]["c07_text_router"]["min_negatives"], 150)

    def test_logprob_extract_and_offline_threshold_sweep(self):
        lp_payload = {
            "content": [
                {"token": "{", "logprob": 0.0},
                {"token": "\"id\": ", "logprob": 0.0},
                {"token": "0", "logprob": -0.05, "top_logprobs": [
                    {"token": "0", "logprob": -0.05},
                    {"token": "-", "logprob": -3.05},
                ]},
                {"token": "}", "logprob": 0.0},
            ]
        }
        conf = e0_text.extract_confidence(lp_payload)
        self.assertAlmostEqual(conf["answer_logprob"], -0.05, places=4)
        self.assertGreater(conf["answer_prob"], 0.95)
        self.assertAlmostEqual(conf["reject_margin"], 3.0, places=4)

        # 180 positives (prob 0.99) + 178 true negatives + 2 low-confidence false accepts (prob 0.72)
        rows = (
            [{"key": f"p{i}", "task": "intent", "gold": 0, "prediction": 0, "error": None, "wall_ms": 100.0, "answer_prob": 0.99} for i in range(180)]
            + [{"key": f"n{i}", "task": "intent", "gold": -1, "prediction": -1, "error": None, "wall_ms": 100.0, "answer_prob": 0.99} for i in range(178)]
            + [{"key": f"fa{i}", "task": "intent", "gold": -1, "prediction": 0, "error": None, "wall_ms": 100.0, "answer_prob": 0.72} for i in range(2)]
        )
        rep = e0_text.sweep_confidence_thresholds(rows, metric="answer_prob", thresholds=(0.0, 0.80, 0.995))
        self.assertTrue(rep["any_gate_pass"])
        self.assertEqual(rep["best_passing"]["threshold"], 0.80)
        self.assertEqual(rep["best_passing"]["false_accept_n"], 0)
        self.assertEqual(rep["best_passing"]["positive_accuracy"], 1.0)
        md = e0_text.format_sweep_markdown(rep)
        self.assertIn("c07_gate_pass", md)
        self.assertIn("0.8", md)


if __name__ == "__main__":
    unittest.main()
