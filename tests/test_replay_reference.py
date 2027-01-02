"""Replay script: exact prompts, scoring, and a full pass against a scripted model. No network."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import exp_a11y_tree_planner as pf
from eval import replay_reference as rr
import ui_tree
from tests.test_runtime_adapter_integration import APP, AdapterCase, button, field, node, screen


class ReplayTest(AdapterCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = rr.main([str(a) for a in argv])
        return code, out.getvalue()

    def live_run(self):
        """A logged run whose last step drops some controls from the prompt."""
        rows = "".join(button(f"第{i}条视频的标题文字", y=400 + 40 * i, h=40) for i in range(40))
        self.start(screen(button("搜索", y=100), node(y=400, h=1700, children=rows)))
        report = self.loop(*['{"action":"swipe_up"}'] * 5, prompt_mode="compact", history_vocab="v3")
        path = self.tmp / "run.json"
        path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        return path, [c.kwargs["messages"] for c in self.chat.call_args_list], report

    def test_kept_view_is_byte_for_byte_the_live_prompt(self):
        path, live, _ = self.live_run()
        frames, skipped = rr.load_frames([path])
        self.assertEqual((5, 0), (len(frames), skipped))
        self.assertEqual(live, [rr.messages_for(f, "kept") for f in frames])
        self.assertGreater(len(frames[-1]["views"]["all"]), len(frames[-1]["views"]["kept"]))

    def test_typed_text_is_redacted_and_counted(self):
        self.start(screen(field("私人内容"), button("搜索", y=300)))
        report = self.loop('{"action":"swipe_up"}', prompt_mode="compact")
        path = self.tmp / "run.json"
        path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        (frame,), _ = rr.load_frames([path])
        self.assertEqual(1, frame["redacted"])
        self.assertNotIn("私人内容", path.read_text(encoding="utf-8"))

    def test_runs_without_frames_are_skipped(self):
        path = self.tmp / "old.json"
        path.write_text(json.dumps({"steps": [{"run_id": "r", "step": 1}]}), encoding="utf-8")
        self.assertEqual(([], 1), rr.load_frames([path]))
        self.assertEqual(1, self.run_main(path)[0])

    def test_acceptance(self):
        accept = [{"action": "click", "label": "教程"}, {"action": "click", "label_exact": "视频"},
                  {"action": "swipe_up", "view": "kept"}, {"action": "type", "text": "推理"}]
        for got, view, want in (
            ({"action": "click", "label": "端侧教程"}, "all", True), ({"action": "click", "label": "视频"}, "all", True),
            ({"action": "click", "label": "短视频"}, "all", False), ({"action": "swipe_up"}, "kept", True),
            ({"action": "swipe_up"}, "all", False), ({"action": "type", "text": "推理", "label": "框"}, "all", True),
            ({"action": "type", "text": "别的", "label": "框"}, "all", False), ({"action": None}, "kept", False),
        ):
            with self.subTest(got=got, view=view):
                self.assertEqual(want, rr.is_accepted(got, accept, view))

    def test_full_pass_separates_budget_from_decision(self):
        path, _, _ = self.live_run()
        frames, _ = rr.load_frames([path])
        shown = {e.label for e in frames[-1]["views"]["kept"]}
        dropped = next(e.label for e in frames[-1]["views"]["all"] if e.label not in shown)
        gold = self.tmp / "gold.jsonl"
        gold.write_text(json.dumps({"run_id": frames[-1]["run_id"], "step": 5,
                                    "accept": [{"action": "click", "label": dropped}]}), encoding="utf-8")

        def model(url, name, messages, **_):
            lines = [ln for ln in messages[1]["content"].splitlines() if dropped in ln and ln.startswith("[")]
            return f'{{"action":"click","id":{lines[0][1:].split("]")[0]}}}' if lines else '{"action":"back"}'
        out = self.tmp / "answers.jsonl"
        with mock.patch.object(rr, "ask", model):
            code, text = self.run_main(path, "--gold", gold, "--base-url", "http://unused", "--out", out)
        self.assertEqual(0, code)
        self.assertIn("kept: 0/1 accepted\nall: 1/1 accepted", text)
        self.assertIn("budget_removed_it 1", text)
        self.assertEqual(10, len(out.read_text(encoding="utf-8").splitlines()))

    def test_same_run_id_in_two_groups_needs_the_group(self):
        _, _, report = self.live_run()
        paths = []
        for name in ("a", "b"):
            paths.append(self.tmp / f"{name}.json")
            steps = [{**s, "config": name} for s in report["steps"]]
            paths[-1].write_text(json.dumps({**report, "steps": steps}, ensure_ascii=False), encoding="utf-8")
        row = {"run_id": report["steps"][0]["run_id"], "step": 2, "accept": [{"action": "swipe_up"}]}
        gold, prompts = self.tmp / "gold.jsonl", self.tmp / "prompts.jsonl"
        gold.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(*paths, "--gold", gold)
        gold.write_text(json.dumps({**row, "config": "b"}), encoding="utf-8")
        _, text = self.run_main(*paths, "--gold", gold, "--only-gold", "--prompts-out", prompts, "--system", "试")
        self.assertIn("10 frames, 0 steps without a logged screen, 1 with accepted answers", text)
        rows = [json.loads(ln) for ln in prompts.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([("b", 2, "试")] * 2, [(r["config"], r["step"], r["messages"][0]["content"]) for r in rows])

    def test_template_never_overwrites_labels(self):
        path, _, _ = self.live_run()
        sheet = self.tmp / "gold.jsonl"
        self.assertEqual(0, self.run_main(path, "--gold-template", sheet)[0])
        self.assertEqual(5, len(sheet.read_text(encoding="utf-8").splitlines()))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(path, "--gold-template", sheet)


if __name__ == "__main__":
    unittest.main()
