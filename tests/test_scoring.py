"""Unit tests for T1: scoring.py, plugins/grpo_rewards.py, and eval/eval_t1.py."""

import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scoring import is_hit, is_missing_point, parse_answer, score
from eval.eval_t1 import mcnemar_test, parse_base_native_output, summarize_jsonl


class TestParseAnswer(unittest.TestCase):
    def test_valid_think_and_answer(self):
        raw = '<think>位于屏幕右下角</think><answer>{"action": "click", "point": [500, 600]}</answer>'
        self.assertEqual(parse_answer(raw), {"action": "click", "point": [500, 600]})

    def test_invalid_json(self):
        raw = '<answer>{"action": "click", "point": [500, }</answer>'
        self.assertIsNone(parse_answer(raw))

    def test_missing_answer_tag(self):
        self.assertIsNone(parse_answer('{"action": "click", "point": [500, 600]}'))

    def test_non_dict_json(self):
        self.assertIsNone(parse_answer("<answer>[1, 2]</answer>"))

    def test_non_string_input(self):
        self.assertIsNone(parse_answer(None))


class TestScoreAndHit(unittest.TestCase):
    def setUp(self):
        self.gt_click = {"action": "click", "bbox": [100, 200, 300, 400]}

    def test_missing_point_scores_zero(self):
        pred = {"action": "click"}
        self.assertEqual(score(pred, self.gt_click), 0.0)
        self.assertFalse(is_hit(pred, self.gt_click))
        self.assertTrue(is_missing_point(pred, self.gt_click))

    def test_inside_bbox_center_and_edge_all_score_one(self):
        for pt in ([200, 300], [100, 200], [300, 400], [100, 350], [299.5, 200.5]):
            pred = {"action": "click", "point": pt}
            self.assertEqual(score(pred, self.gt_click), 1.0)
            self.assertTrue(is_hit(pred, self.gt_click))
            self.assertFalse(is_missing_point(pred, self.gt_click))

    def test_outside_bbox_decays_by_edge_distance(self):
        # 50 units right of right edge (x2=300), y inside [200, 400]
        pred_edge = {"action": "click", "point": [350, 300]}
        self.assertAlmostEqual(score(pred_edge, self.gt_click), 0.2 * math.exp(-1.0), places=6)
        self.assertFalse(is_hit(pred_edge, self.gt_click))

        # Diagonal distance sqrt(30^2 + 40^2) = 50 from bottom-right corner (300, 400)
        pred_diag = {"action": "click", "point": [330, 440]}
        self.assertAlmostEqual(score(pred_diag, self.gt_click), 0.2 * math.exp(-1.0), places=6)
        self.assertFalse(is_hit(pred_diag, self.gt_click))

        # Farther point has strictly smaller reward
        pred_far = {"action": "click", "point": [500, 600]}
        self.assertLess(score(pred_far, self.gt_click), score(pred_edge, self.gt_click))

    def test_wrong_action_scores_zero(self):
        pred = {"action": "scroll", "point": [200, 300]}
        self.assertEqual(score(pred, self.gt_click), 0.0)
        self.assertFalse(is_hit(pred, self.gt_click))

    def test_malformed_point_scores_zero(self):
        for bad in ([200], [200, 300, 400], "200,300", None, [float("nan"), 300], [float("inf"), 300]):
            pred = {"action": "click", "point": bad}
            self.assertEqual(score(pred, self.gt_click), 0.0)
            self.assertFalse(is_hit(pred, self.gt_click))

    def test_none_pred_scores_zero(self):
        self.assertEqual(score(None, self.gt_click), 0.0)
        self.assertFalse(is_hit(None, self.gt_click))

    def test_non_bbox_action_hit(self):
        gt_back = {"action": "back"}
        self.assertEqual(score({"action": "back"}, gt_back), 1.0)
        self.assertTrue(is_hit({"action": "back"}, gt_back))
        self.assertEqual(score({"action": "click"}, gt_back), 0.0)


class TestGRPORewardPlugin(unittest.TestCase):
    def test_plugin_with_mocked_swift(self):
        fake_swift = types.ModuleType("swift")
        fake_rewards = types.ModuleType("swift.rewards")

        class DummyORM:
            pass

        fake_rewards.ORM = DummyORM
        fake_rewards.orms = {}
        fake_swift.rewards = fake_rewards

        orig_swift = sys.modules.get("swift")
        orig_rewards = sys.modules.get("swift.rewards")
        sys.modules["swift"] = fake_swift
        sys.modules["swift.rewards"] = fake_rewards
        try:
            plugin_path = ROOT / "plugins" / "grpo_rewards.py"
            spec = importlib.util.spec_from_file_location("test_grpo_rewards", plugin_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            self.assertIn("gui_grounding", fake_rewards.orms)
            orm = fake_rewards.orms["gui_grounding"]()
            gt_sol = json.dumps({"action": "click", "bbox": [100, 200, 300, 400]})
            comps = [
                '<think>ok</think><answer>{"action": "click", "point": [150, 250]}</answer>',
                '<think>missing</think><answer>{"action": "click"}</answer>',
                '<think>bad json</think><answer>{broken}</answer>',
                '<think>wrong action</think><answer>{"action": "back"}</answer>',
            ]
            rewards = orm(comps, [gt_sol] * len(comps))
            self.assertEqual(rewards, [1.0, 0.0, 0.0, 0.0])
        finally:
            if orig_swift is not None:
                sys.modules["swift"] = orig_swift
            else:
                sys.modules.pop("swift", None)
            if orig_rewards is not None:
                sys.modules["swift.rewards"] = orig_rewards
            else:
                sys.modules.pop("swift.rewards", None)


class TestEvalHelpers(unittest.TestCase):
    def test_parse_base_native_resized_px(self):
        raw = '```json\n{"point": [140, 280]}\n```'
        parsed = parse_base_native_output(raw, resized_w=280, resized_h=560, coord_space="resized_px")
        self.assertEqual(parsed["action"], "click")
        self.assertEqual(parsed["point"], [500.0, 500.0])

    def test_parse_base_native_bbox_2d(self):
        raw = '{"bbox_2d": [100, 200, 300, 400]}'
        parsed = parse_base_native_output(raw, resized_w=400, resized_h=800, coord_space="resized_px")
        self.assertEqual(parsed["point"], [500.0, 375.0])

    def test_mcnemar_exact(self):
        rows_a = [{"index": i, "hit": h} for i, h in enumerate([True, True, False, False, True])]
        rows_b = [{"index": i, "hit": h} for i, h in enumerate([True, False, True, False, True])]
        res = mcnemar_test(rows_a, rows_b)
        self.assertEqual(res["both_hit"], 2)
        self.assertEqual(res["a_only_hit"], 1)
        self.assertEqual(res["b_only_hit"], 1)
        self.assertEqual(res["both_miss"], 1)
        self.assertEqual(res["exact_p_value"], 1.0)
        self.assertEqual(len(res["diff_samples"]), 2)

    def test_mcnemar_rejects_different_instructions(self):
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            mcnemar_test([{"index": 0, "instruction": "打开"}], [{"index": 0, "instruction": "关闭"}])

    def test_speed_report_includes_failures_and_handles_legacy_logs(self):
        rows = [
            {"latency_ms": i, "hit": i < 9, "generated_tokens": i * 2}
            for i in range(1, 11)
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eval.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            summary = summarize_jsonl(str(path))
            self.assertEqual(summary["hit_pct"], 80)
            self.assertEqual(summary["p50_latency_ms"], 5.5)
            self.assertEqual(summary["p90_latency_ms"], 9)
            self.assertEqual(summary["avg_generated_tokens"], 11)
            del rows[0]["generated_tokens"]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertIsNone(summarize_jsonl(str(path))["avg_generated_tokens"])


if __name__ == "__main__":
    unittest.main()
