"""Offline tests for eval_planner metrics, error diagnosis and rescoring. No model is contacted."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from eval import eval_b04_planner as ev


def rec(gold, pred, lang="zh", size=5, error="", **extra):
    """Record built from action dicts with the evaluator's own match rules. pred=None: parse failure."""
    return {
        "lang": lang, "tree_size": size, "error": error,
        "gold_action": gold["action"], "pred_action": pred["action"] if pred else None,
        "parse_ok": pred is not None,
        "action_ok": bool(pred) and pred["action"] == gold["action"],
        "target_ok": ev._is_target_match(pred, gold), "exact_ok": ev._is_exact_match(pred, gold), **extra,
    }


DONE, BACK, SWIPE = {"action": "done", "result": "x"}, {"action": "back"}, {"action": "swipe_up"}


def click(i):
    return {"action": "click", "id": i}


def typed(i, text):
    return {"action": "type", "id": i, "text": text}


def row(gold, controls=2, lang="zh"):
    lines = "\n".join(f"[{i}] 按钮{i}|Btn|clk" for i in range(controls))
    return {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": f"目标:测试\n包:a\n历史:无\n控件:\n{lines}\n动作:"},
            {"role": "assistant", "content": json.dumps(gold)},
        ],
        "meta": {"lang": lang, "episode_id": "e1"},
    }


class MetricTests(unittest.TestCase):
    def test_done_and_back_rates(self):
        m = ev.compute_metrics([
            rec(DONE, DONE), rec(DONE, DONE), rec(DONE, BACK), rec(DONE, None),
            rec(click(1), DONE), rec(click(1), click(1)), rec(BACK, BACK), rec(SWIPE, BACK),
        ])
        self.assertEqual((4, 3), (m["done_gold_n"], m["done_pred_n"]))
        self.assertEqual(0.5, m["done_recall"])          # an unparsed answer is a missed done
        self.assertEqual(0.6667, m["done_precision"])
        self.assertEqual((2, 7, 0.2857), (m["false_back_count"], m["false_back_denom"], m["false_back_rate"]))
        self.assertEqual((1, 4), (m["false_done_count"], m["false_done_denom"]))

    def test_never_done_planner_is_exposed(self):
        m = ev.compute_metrics([rec(DONE, BACK), rec(click(1), click(1))])
        self.assertEqual((0.0, 0.0), (m["false_done_rate"], m["done_recall"]))
        self.assertIsNone(m["done_precision"])

    def test_undefined_rates_are_none(self):
        self.assertIsNone(ev.compute_metrics([rec(BACK, BACK)])["done_recall"])
        self.assertIsNone(ev.compute_metrics([rec(BACK, BACK)])["false_back_rate"])
        self.assertEqual({"n": 0}, ev.compute_metrics([]))


class DiagnosisTests(unittest.TestCase):
    def test_each_cause(self):
        for want, gold, pred in (
            (None, click(1), click(1)),
            (None, DONE, {"action": "done", "result": "other"}),
            ("wrong_action", click(1), BACK),
            ("wrong_action", click(1), typed(1, "a")),
            ("wrong_target", click(1), click(2)),
            ("wrong_target", typed(1, "a"), typed(2, "b")),
            ("wrong_text", typed(1, "a"), typed(1, "b")),
            ("parse_error", BACK, None),
        ):
            with self.subTest(gold=gold, pred=pred):
                self.assertEqual(want, ev.classify_error(rec(gold, pred)))

    def test_breakdown_adds_up(self):
        records = [
            rec(click(1), click(1), "en", 0), rec(click(1), click(2), "en", 8),
            rec(BACK, click(0), "zh", 9), rec(BACK, click(0), "zh", 16), rec(typed(0, "a"), typed(0, "b"), "zh", 24),
            rec(BACK, None, "zh", 25, "URLError:<refused>"),
            rec(BACK, None, "", None, "wrong_id:out_of_range(9,n=2)"),
        ]
        d = ev.diagnose_errors(records)
        self.assertEqual((7, 6, 2, 1, 1, 2), tuple(
            d["overall"][k] for k in ("n", "misses", "wrong_action", "wrong_target", "wrong_text", "parse_error")))
        self.assertEqual({"back->click": 2}, d["overall"]["wrong_action_pairs"])
        self.assertEqual({"URLError:<refused>": 1, "wrong_id:out_of_range": 1}, d["overall"]["parse_error_reasons"])
        self.assertEqual({"en": 2, "zh": 4, "unknown": 1}, {k: v["n"] for k, v in d["by_lang"].items()})
        self.assertEqual(["0", "1-8", "9-16", "17-24", "25+", "unknown"], list(d["by_tree_size"]))
        self.assertEqual(2, d["by_tree_size"]["9-16"]["wrong_action"])
        self.assertEqual({"0": 1, "1-8": 1}, {k: v["n"] for k, v in d["by_lang"]["en"]["by_tree_size"].items()})
        for groups in (d["by_lang"], d["by_tree_size"]):
            self.assertEqual(7, sum(b["n"] for b in groups.values()))
            for block in [d["overall"], *groups.values()]:
                self.assertEqual(block["misses"], sum(block[k] for k in ev.ERROR_KINDS))

    def test_empty(self):
        d = ev.diagnose_errors([])
        self.assertEqual((0, None), (d["overall"]["n"], d["overall"]["miss_rate"]))
        self.assertEqual(["en", "zh"], list(d["by_lang"]))


class ReportTests(unittest.TestCase):
    ROWS = [row(click(1), 2, "en"), row(DONE, 10), row(BACK, 30)]
    OUTPUTS = ['{"action":"click","id":1}', '{"action":"back"}', "not json"]

    def evaluate(self, **kw):
        chat = mock.Mock(side_effect=[(o, {}, 0.0) for o in self.OUTPUTS])
        with mock.patch.object(ev, "chat", chat), contextlib.redirect_stdout(io.StringIO()):
            return ev.evaluate_model_on_rows(self.ROWS, base_url="http://unused", **kw), chat

    def test_summary_has_diagnosis(self):
        (summary, records), _ = self.evaluate()
        self.assertEqual([2, 10, 30], [r["tree_size"] for r in records])
        self.assertEqual(0.0, summary["overall"]["done_recall"])
        d = summary["error_diagnosis"]
        self.assertEqual((2, 1, 1), tuple(d["overall"][k] for k in ("misses", "wrong_action", "parse_error")))
        self.assertEqual({"done->back": 1}, d["by_lang"]["zh"]["wrong_action_pairs"])

    def test_old_predictions_resume_and_rescore(self):
        with tempfile.TemporaryDirectory() as tmp:
            preds, rows, out = (Path(tmp) / n for n in ("preds.jsonl", "val.jsonl", "out.json"))
            (summary, _), _ = self.evaluate(checkpoint_jsonl=preds)
            old = [json.loads(ln) for ln in preds.read_text(encoding="utf-8").splitlines()]
            for r in old:
                del r["tree_size"]
            preds.write_text("\n".join(map(json.dumps, old)), encoding="utf-8")
            rows.write_text("\n".join(map(json.dumps, self.ROWS)), encoding="utf-8")

            (resumed, _), chat = self.evaluate(checkpoint_jsonl=preds)
            chat.assert_not_called()
            self.assertEqual(summary, resumed)

            with mock.patch.object(ev, "health", side_effect=AssertionError("offline only")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(0, ev.main(["--rescore", str(preds), "--eval-jsonl", str(rows), "--out", str(out)]))
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(3, result["matched_eval_rows"])
            self.assertEqual(json.loads(json.dumps(summary)), result["model"])

            unmatched = ev.rescore_predictions(old)
            self.assertEqual(["unknown"], list(unmatched["model"]["error_diagnosis"]["by_tree_size"]))

    def test_compare_markdown(self):
        def report(**metrics):
            return {"eval_n": 1, "model": {"overall": {"false_done_rate": 0.0, **metrics}}}
        md = ev.build_v1_vs_v2_compare_markdown(
            report(), report(done_gold_n=36, done_recall=0.5, done_precision=1.0, false_back_rate=0.1))
        self.assertIn("PASS: False Done Rate <= 3%", md)  # exactly 0 used to be reported as FAIL
        self.assertIn("| Done Recall (n=36) | — | 50.00% | — |", md)
        self.assertIn("FAIL: False Done Rate <= 3%",
                      ev.build_v1_vs_v2_compare_markdown(report(), {"eval_n": 1, "model": {"overall": {}}}))


if __name__ == "__main__":
    unittest.main()
