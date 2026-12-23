"""Offline checks for C06. No device calls."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import bench_c06_tasks as bench
from eval import bench_c06_writes as writes
from task_agent import note_task
from ui_tree import parse


class TestC06(unittest.TestCase):
    build = "OS3.0.310.0.WMCCNXM"

    def test_matching_field_and_xiaomi_channel(self):
        for value in ("OS版本 3.0.310.0.WMCCNXM.C11", "系统版本 OS3.0.310.0.WMCCNXM",
                      "MIUI 版本：3.0.310.0.WMCCNXM", "Android版本 16", "Android version Android 16"):
            with self.subTest(value=value):
                self.assertTrue(bench.version_matches(value, "16", self.build))

    def test_wrong_versions_fragments_and_empty_properties(self):
        for value in ("", "OS", "OS版本", "OS版本 16", "Android版本 116", "Android 版本 16.1",
                      "Android版本 15", "Android版本 16 GB", "OS版本 3.0.311.0.WMCCNXM.C11",
                      "OS版本 3.0.310.0.WMCCNXM.C11junk", "OS版本 3.0.310.0.WMCCNXM.1",
                      "OS版本 3.0.310.0.WMCCNXM.C11 Android版本 16", "设备容量 16"):
            with self.subTest(value=value):
                self.assertFalse(bench.version_matches(value, "16", self.build))
        self.assertFalse(bench.version_matches("Android版本 16", "", self.build))
        self.assertFalse(bench.version_matches("OS版本 3.0.310.0.WMCCNXM", "16", ""))

    def test_failures_in_denominator_and_nearest_rank_p90(self):
        rows = [{"status": "ok", "ms": i, "oracle_ok": i > 2} for i in range(1, 11)]
        rows[0]["status"] = "timeout"
        self.assertEqual(bench._summarize(rows), dict(n=10, success=8, success_rate=0.8,
                                                      wrong_completions=1, p50_ms=5.5, p90_ms=9))

    def test_process_timeout_and_bad_output(self):
        with patch.object(bench.subprocess, "run", side_effect=subprocess.TimeoutExpired("demo", 90)):
            self.assertEqual(bench._run_demo([])[0]["status"], "timeout")
        with patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "bad")):
            self.assertEqual(bench._run_demo([])[0]["status"], "parse_error")

    def test_interrupt_restores_and_verifies_auto_and_preserves_partial_results(self):
        night = ["auto"]

        def shell(cmd):
            if cmd.startswith("cmd uimode night "):
                night.append(cmd.split()[-1])
            return "Night mode: " + night[-1]

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "result.json"
            runs = [({"status": "ok"}, 2), KeyboardInterrupt()]
            with (patch.object(sys, "argv", ["bench", "--only", "dark", "--runs", "2", "--out", str(out)]),
                  patch.object(bench, "_run_demo", side_effect=runs), patch.object(bench, "adb"),
                  patch.object(bench, "_shell", side_effect=shell), patch.object(bench, "_reset_to_home"),
                  patch("builtins.print"), self.assertRaises(KeyboardInterrupt)):
                bench.main()
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(night, ["auto", "yes", "no", "auto"])
            self.assertTrue(report["night_restored"])
            self.assertEqual(report["tasks"]["dark_mode"]["summary"]["wrong_completions"], 1)

    def test_unknown_initial_mode_aborts_before_mutation(self):
        with (patch.object(sys, "argv", ["bench"]), patch.object(bench, "_shell", return_value="unknown"),
              patch.object(bench, "adb") as adb, patch.object(sys, "stderr"), self.assertRaises(SystemExit)):
            bench.main()
        adb.assert_not_called()


class TestC06Writes(unittest.TestCase):
    def test_writes_disabled_without_explicit_opt_in(self):
        with (patch.object(sys, "argv", ["bench", "--task", "note"]), patch.object(sys, "stderr"),
              patch.object(writes, "run_note") as run, self.assertRaises(SystemExit)):
            writes.main()
        run.assert_not_called()

    def test_agent_does_not_accept_substrings_or_toolbar_as_note_content(self):
        task = note_task("C06a")
        text = '<node package="com.miui.notes" text="{}" bounds="[1,1][40,40]"/>'
        editor = text.replace('text=', 'class="android.widget.EditText" text=')

        def facts(xml):
            return task.observe(parse("<hierarchy>" + xml + "</hierarchy>")).facts

        for wrong in ("C06-ab", "C06A", "C06abc"):
            self.assertNotIn("saved", facts(text.format(wrong)))
        self.assertNotIn("typed", facts(editor.format("正文") + text.format("C06a")))
        self.assertIn("typed", facts(editor.format("C06a")))
        self.assertIn("saved", facts(text.format("C06a")))

    def test_note_requires_exact_random_token_after_relaunch(self):
        screen = '<hierarchy><node text="笔记" package="com.miui.notes" bounds="[1,1][20,20]"/></hierarchy>'
        editor = screen.replace("text=", 'class="android.widget.EditText" text=')
        self.assertIsNone(writes.note_list_labels(parse(editor)))
        self.assertIsNone(writes.note_list_labels(parse(screen.replace("com.miui.notes", "other"))))
        for labels, expected in (({"C06abc"}, True), ({"C06abcdef"}, False), (None, None)):
            with (patch.object(writes, "open_notes_list", side_effect=[{"笔记"}, labels]),
                  patch.object(writes, "_run_demo", return_value=({"status": "ok"}, 15)),
                  patch.object(writes.secrets, "token_hex", return_value="abc"),
                  patch.object(writes, "dump_xml", return_value=screen),
                  patch.object(writes, "_reset_to_home"), patch.object(writes, "adb") as adb):
                self.assertIs(writes.run_note()["oracle_ok"], expected)
                adb.assert_called_once_with("shell", "am", "force-stop", writes.NOTES, timeout=5)

    def test_note_uncertain_result_never_force_stops_editor(self):
        with (patch.object(writes, "open_notes_list", return_value={"笔记"}),
              patch.object(writes, "_run_demo", return_value=({"status": "timeout"}, 90)),
              patch.object(writes, "_reset_to_home"), patch.object(writes, "adb") as adb):
            self.assertIsNone(writes.run_note()["oracle_ok"])
            adb.assert_not_called()

    def test_unknown_verification_distinct_from_false_and_no_cancellation_coverage(self):
        rows = [{"status": "ok", "oracle_ok": None, "initial_state": "saved", "ms": 30}]
        summary = writes.summarize(rows)
        self.assertEqual(summary["success"], 0)
        self.assertEqual(summary["unverified"], 1)
        self.assertEqual(summary["wrong_completions"], 0)
        self.assertIsNone(summary["wrong_cancellations"])
        rows.append(dict(rows[0], oracle_ok=False))
        self.assertEqual(writes.summarize(rows)["wrong_cancellations"], 1)
        self.assertEqual(writes.summarize(rows)["wrong_completions"], 1)
