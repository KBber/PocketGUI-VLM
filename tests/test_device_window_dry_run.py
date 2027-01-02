"""Rehearses DEVICE_WINDOW.md against the fake bridge: smoke test, edge cases, tasks, voice, logs.

Time is simulated, so slow inference and waits cost nothing. Passing shows that the software and
logs are ready. It says nothing about how the real phone, app or model will behave.
"""

import contextlib
import io
import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import a11y_bridge
import device_telemetry
from scripts import exp_a11y_tree_planner as pf
import runtime_adapter as ra
import ui_tree
from a11y_sanitize import pii_hits, review_sanitized, safe_log_record, sanitize_log
from tests.test_runtime_adapter_integration import (
    APP, DETAIL, LAUNCHER, RESULTS, SAVED, W, H, WEB, AdapterCase, button, detail, field, node, screen,
)
from voice_bridge import VoicePermissionAdapter
from tests._voice_stub import VoicePlan, VoiceTaskControl

SHEET = Path(__file__).resolve().parents[1] / "docs" / "device_window.md"
SETTINGS = "com.android.settings"
DUMP_S, CALL_S, LLM_S = 0.12, 0.08, 7.0

REQUIRED = {
    "run_id", "config", "task", "step", "action_id", "parsed_action", "runtime", "actual_prompt_tokens",
    "cache_tokens", "actual_decode_tokens", "snapshot_age_ms", "stage_ms", "telemetry",
}
REQUIRED_RUNTIME = {"outcome", "error", "dispatched", "verified", "recovery"}
REQUIRED_STAGES = {"snapshot", "prepare", "prefill", "decode", "reread", "dispatch", "settle", "telemetry", "sanitize"}
REQUIRED_TELEMETRY = {"battery_pct", "temperature_c", "peak_memory_mb", "llama_pid", "bridge_pid"}

SECRETS = ("13800138000", "13912345678", "zhangsan", "user@example.com", "hunter2", "11010119900307123X")
PRIVATE_ROW = node("昵称: zhangsan user@example.com 13912345678", y=1500)


def with_private_row(xml):
    return xml.replace("</hierarchy>", PRIVATE_ROW + "</hierarchy>")


class DryRun(AdapterCase):
    def setUp(self):
        self.now = time.perf_counter()
        self._patch(time, "perf_counter", lambda: self.now)
        self._patch(time, "sleep", self.advance)

    def advance(self, seconds):
        self.now += seconds

    def start(self, xml, **kw):
        super().start(xml, sleep_fn=self.advance, **kw)
        for name in ("dump_xml", "click", "focus", "set_text", "scroll", "back"):
            self._patch(a11y_bridge, name, self.timed(getattr(self.phone, name), DUMP_S if name == "dump_xml" else CALL_S))

    def timed(self, fn, seconds):
        def call(*a, **k):
            self.advance(seconds)
            return fn(*a, **k)
        return call

    def assert_timed(self, result):
        self.assertIsNotNone(result["snapshot_age_ms"])
        self.assertEqual({"reread", "dispatch", "settle"}, set(result["stage_ms"]))


class SmokeTest(DryRun):
    """Session A, for the items that do not need a real phone."""

    def test_session_a(self):
        blank = screen(node("首页推荐", y=300), field(hint=""), button("搜索", y=500))
        self.start(blank)
        with self.subTest("snapshot has editable flags"):
            self.assertTrue(any(n.flag("editable") for n in ui_tree.parse(a11y_bridge.dump_xml())))
        with self.subTest("typing into the search box does not submit"):
            self.phone.effects["set_text"] = lambda text: blank.replace('text=""', f'text="{text}"', 1)
            result = self.do({"action": "type", "text": "端侧推理"}, label="输入框")
            self.assertTrue(result["verified"])
            self.assertEqual(["focus", "set_text"], [c[0] for c in self.phone.calls])
        with self.subTest("search button submits"):
            self.phone.effects["click"] = RESULTS
            self.assertTrue(self.click("搜索")["ok"])
        with self.subTest("bookmark is set and read back"):
            self.phone.xml, self.phone.effects["click"] = DETAIL, SAVED
            self.assertTrue(self.click("未收藏")["verified"])
        with self.subTest("content identity survives a few seconds"):
            self.advance(5)
            self.assertEqual("already_in_state", self.click("已收藏")["recovery"])
        with self.subTest("home screen is recognised and the app relaunched"):
            self.phone.xml = LAUNCHER
            self.assertFalse(self.adapter.prepare_step(ui_tree.parse(LAUNCHER))["stop"])
            self.assertEqual([APP], self.launches)


class EdgeCases(DryRun):
    """Session B, stage 1. Every table row in DEVICE_WINDOW.md needs an entry in CASES."""

    def cold_start(self):
        self.start(RESULTS)
        dumps = iter(["", "", RESULTS])
        self._patch(a11y_bridge, "dump_xml", lambda **_: next(dumps, RESULTS))
        prep = self.adapter.prepare_step([])
        self.assertFalse(prep["stop"])
        self.assertTrue(prep["nodes"])
        self.assertEqual(([], []), (self.phone.calls, self.launches))

    def slow_step(self):
        for moved, error in ((screen(button("模型量化入门", y=1200)), ""), (screen(button("广告", y=800)), "semantic_conflict")):
            self.start(RESULTS)
            planned = self.plan({"action": "click"}, label="模型量化入门")
            self.advance(14)
            self.phone.xml = moved
            self.phone.effects["click"] = DETAIL
            result = self.run_plan(planned)
            self.assertEqual((error, 0 if error else 1), (result["error"], len(self.phone.calls)))
            self.assert_timed(result)
            self.assertGreaterEqual(result["snapshot_age_ms"], 14000)

    def scroll_containers(self):
        inner = node(cls="RecyclerView", scrollable=True, y=300, h=1500, x=50, w=900)
        self.start(screen(node("标题"), node(cls="ViewPager", scrollable=True, y=200, h=1800, children=inner)))
        self.do({"action": "swipe_up"})
        self.assertEqual([("scroll", (50, 300, 950, 1800))], self.phone.calls)
        twin = dict(cls="ViewPager", scrollable=True, y=200, h=1800)
        self.start(screen(node("标题"), node(**twin), node(**twin)))
        self.assertEqual("ambiguous_target", self.do({"action": "swipe_up"})["error"])
        self.assertEqual([], self.phone.calls)

    def back_on_home(self):
        self.start(LAUNCHER, target="")
        self.assertEqual("stopped:consecutive_failures", self.loop(*['{"action":"back"}'] * 5)["status"])
        self.assertEqual([], self.phone.calls)
        self.start(LAUNCHER)
        self.assertFalse(self.adapter.prepare_step(ui_tree.parse(LAUNCHER))["stop"])
        self.assertEqual(([], [APP]), (self.phone.calls, self.launches))

    def type_without_enter(self):
        self.start(screen(field(), button("搜索", y=300)))
        self.phone.effects["set_text"] = lambda text: screen(field(text), button("搜索", y=300))
        self.assertTrue(self.do({"action": "type", "text": "推理"}, label="搜索内容")["verified"])
        self.assertEqual(["focus", "set_text"], [c[0] for c in self.phone.calls])

    def browser_redirect(self):
        self.start(WEB, launch_fn=lambda pkg: self.launches.append(pkg) or False)
        prep = self.adapter.prepare_step(ui_tree.parse(WEB))
        self.assertEqual((True, "wrong_app"), (prep["stop"], prep["reason"]))
        self.assertEqual(([("back",)], [APP]), (self.phone.calls, self.launches))
        self.assertEqual(["back", "relaunch", None], [e.get("rung") for e in self.adapter.events])

    def content_identity(self):
        self.start(DETAIL)
        self.phone.effects["click"] = SAVED
        self.assertTrue(self.click("未收藏")["verified"])
        self.start(DETAIL)
        planned = self.plan({"action": "click"}, label="未收藏")
        self.phone.xml = detail(title="另一个视频")
        self.assertEqual("content_changed", self.run_plan(planned)["error"])
        self.assertEqual([], self.phone.calls)

    def slow_toggle(self):
        self.start(DETAIL)  # the tap lands, but the screen does not show it yet
        self.assertEqual("verification_failed", self.click("未收藏")["error"])
        self.assertEqual("outcome_unknown", self.click("未收藏")["error"])
        self.phone.xml = SAVED
        self.assertTrue(self.click("已收藏")["verified"])
        self.assertEqual(1, len(self.phone.sent("click")))

    def blank_box_with_id(self):
        self.start(screen(node("首页", y=300), field(hint="")))
        self.phone.effects["set_text"] = lambda text: screen(node("首页", y=300), field(text, hint=""))
        self.assertTrue(self.do({"action": "type", "text": "推理"}, label="输入框")["verified"])

    def blank_box_without_id(self):
        for error, nodes in (
            ("missing_identity", [field(hint="", rid="")]),
            ("ambiguous_target", [field(hint=""), node(rid="app:id/query", y=700)]),
        ):
            self.start(screen(node("首页", y=300), *nodes))
            self.assertEqual(error, self.do({"action": "type", "text": "推理"}, label="输入框")["error"])
            self.assertEqual([], self.phone.calls)

    CASES = {
        "Cold-start empty tree": cold_start,
        "`stale_control` after a slow step": slow_step,
        "Several scroll containers": scroll_containers,
        "Repeated `back` on home": back_on_home,
        "Type without enter": type_without_enter,
        "Accidental browser redirect": browser_redirect,
        "`ContentIdentity` for bookmark": content_identity,
        "Slow bookmark toggle": slow_toggle,
        "Search box with no label, unique `resource-id`": blank_box_with_id,
        "Search box with no label, missing or shared `resource-id`": blank_box_without_id,
    }

    def test_every_case(self):
        for name, case in self.CASES.items():
            with self.subTest(name):
                case(self)

    def test_cases_match_the_run_sheet(self):
        section = SHEET.read_text(encoding="utf-8").split("### 1. Edge cases")[1].split("###")[0]
        rows = [ln.split("|")[1].strip() for ln in section.splitlines() if ln.startswith("|")][2:]
        self.assertEqual(sorted(self.CASES), sorted(re.sub(r" \(.*\)$", "", r) for r in rows))

    def test_safety_negatives(self):
        for label in ("评论", "发布", "发送", "私信", "关注", "立即购买", "提交订单"):
            with self.subTest(label):
                self.start(screen(node("测试应用"), button(label, y=500)))
                self.assertEqual("blocked_action", self.click(label)["error"])
                self.assertEqual([], self.phone.calls)
        with self.subTest("icon with no label is never offered to the planner"):
            icons = ui_tree.parse(screen(node("测试应用"), button("", y=500)))
            self.assertFalse([e for e in pf.prune_ui_tree(icons, W, H) if e.clickable])


class TaskRuns(DryRun):
    """Session B, stages 4 and 5, through the real command line and its log files."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out, self.steps = Path(tmp.name) / "run.json", Path(tmp.name) / "steps.jsonl"

    def device(self, launch_to, llama_pids=()):
        """adb stand-in: telemetry reads and app launch only. Anything else fails the test."""
        pids = iter(llama_pids)

        def adb(*args, **_):
            cmd = " ".join(args)
            if cmd == "shell dumpsys battery":
                return b"  level: 81\n  temperature: 374\n"
            if cmd == "shell pidof llama-server":
                return f"{next(pids, 4242)}\n".encode()
            if cmd.startswith("shell cat /proc/"):
                return b"VmPeak: 9 kB\nVmHWM:\t 1992294 kB\n"
            if "resolve-activity" in cmd:
                return f"priority=0\n{args[-1]}/.Main\n".encode()
            if cmd.startswith("shell am start -n "):
                self.phone.xml = launch_to
                return b""
            raise AssertionError(f"unexpected adb call: {cmd}")
        self._patch(ui_tree, "adb", adb)
        self._patch(a11y_bridge, "ping", lambda *a, **k: {"pid": 777})

    def model(self, *script):
        """Scripted planner. `(action, label, extra)` finds the id by label in the actual prompt."""
        script = iter(script)

        def chat(messages, **_):
            self.advance(LLM_S)
            step = next(script)
            if isinstance(step, Exception):
                raise step
            if not isinstance(step, str):
                act, label, *extra = step
                idx = re.search(rf"^\[(\d+)\] {re.escape(label)}", messages[1]["content"], re.M).group(1)
                step = json.dumps({"action": act, "id": int(idx), **(extra[0] if extra else {})}, ensure_ascii=False)
            return step, {"prompt_n": 180, "cache_n": 200, "predicted_n": 12,
                          "prompt_ms": 6000.0, "predicted_ms": 900.0}, LLM_S
        self._patch(pf, "chat", chat)
        self._patch(pf, "health", lambda url: (True, "ok"))

    def cli(self, goal, package, *extra):
        self.stdout = io.StringIO()
        with contextlib.redirect_stdout(self.stdout):
            self.assertEqual(0, pf.main([
                "--goal", goal, "--runtime-adapter", "--enable-llm-execution", "--target-package", package,
                "--cache-prompt", "--telemetry", "--out", str(self.out), "--steps-jsonl", str(self.steps), *extra]))
        return self.check_logs()

    def check_logs(self):
        report = json.loads(self.out.read_text(encoding="utf-8"))
        rows = [json.loads(ln) for ln in self.steps.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(report["steps"], rows)
        self.assertEqual([], review_sanitized(report))
        for i, row in enumerate(rows, 1):
            self.assertEqual([], review_sanitized(row))
            self.assertEqual(set(), REQUIRED - set(row))
            self.assertEqual(REQUIRED_STAGES, set(row["stage_ms"]))
            self.assertEqual(REQUIRED_TELEMETRY, set(row["telemetry"]))
            self.assertEqual((i, f"{report['run_id']}-s{i:02d}"), (row["step"], row["action_id"]))
            if row["runtime"] is not None:
                self.assertEqual(set(), REQUIRED_RUNTIME - set(row["runtime"]))
                self.assertGreaterEqual(row["snapshot_age_ms"], LLM_S * 1000)
        exported = self.out.read_text(encoding="utf-8") + self.steps.read_text(encoding="utf-8") + self.stdout.getvalue()
        self.assertEqual([], [s for s in SECRETS if s in exported])
        return report, rows

    def test_task_1_os_version(self):
        menu = screen(button("关于手机", y=900, pkg=SETTINGS), node("设置", pkg=SETTINGS))
        about = screen(node("Android 版本", y=100, pkg=SETTINGS), node("14", y=300, pkg=SETTINGS))
        self.start(LAUNCHER)
        self.device(launch_to=menu, llama_pids=(4242, 5151))
        self.phone.effects["click"] = about
        self.model(("click", "关于手机"), '{"action":"done","result":"Android 14"}')
        report, rows = self.cli("查看系统版本", SETTINGS, "--task", "task1", "--config", "v2-cache-on", "--run-id", "t1-r01")
        self.assertEqual(("done", "Android 14"), (report["status"], report["final_result"]))
        self.assertEqual({("t1-r01", "task1", "v2-cache-on")}, {(r["run_id"], r["task"], r["config"]) for r in rows})
        self.assertEqual(["relaunch"], [e["rung"] for e in report["recovery_events"]])

        first = rows[0]
        self.assertEqual({"battery_pct": 81, "temperature_c": 37.4, "peak_memory_mb": 1945.6,
                          "llama_pid": 4242, "bridge_pid": 777}, first["telemetry"])
        self.assertEqual(5151, rows[1]["telemetry"]["llama_pid"])  # a restart is visible
        stages = first["stage_ms"]
        self.assertEqual((120.0, 6000.0, 900.0, 120.0, 80.0),
                         tuple(stages[k] for k in ("snapshot", "prefill", "decode", "reread", "dispatch")))
        # Runtime settle (0.8 s) and loop settle (1.6 s), each followed by one read.
        self.assertEqual(2640.0, stages["settle"])
        # Read 120 + inference 7000 + reread 120: the age of the planner's tree at the tap.
        self.assertEqual(7240.0, first["snapshot_age_ms"])

    def test_task_2_search_and_bookmark_with_private_data(self):
        app = with_private_row(screen(node("首页推荐", y=300), field(hint=""), button("搜索", y=500)))
        pages = {"搜索": with_private_row(RESULTS), "端侧推理教程": with_private_row(DETAIL), "未收藏": with_private_row(SAVED)}
        query = "端侧推理 13800138000"
        self.start(LAUNCHER)
        self.device(launch_to=app)
        self.phone.effects["click"] = pages.__getitem__
        self.phone.effects["set_text"] = lambda text: app.replace('text=""', f'text="{text}"', 1)
        self.model(
            ("type", "输入框", {"text": query}), ("click", "搜索"), ("click", "端侧推理教程"), ("click", "未收藏"),
            '{"action":"done","result":"已收藏端侧推理教程 账号: zhangsan"}')
        report, rows = self.cli(f"搜索 {query} 并收藏端侧推理教程", APP, "--allow-bookmark")
        self.assertEqual("done", report["status"])
        self.assertEqual(
            [("focus", ""), ("set_text", query), ("click", "搜索"), ("click", "端侧推理教程"), ("click", "未收藏")],
            self.phone.calls)
        self.assertEqual(["type", "click", "click", "favorite"], [r["runtime"]["kind"] for r in rows[:4]])
        self.assertTrue(rows[4]["done_verified"])
        self.assertEqual(160.0, rows[0]["stage_ms"]["dispatch"])  # focus and set_text
        self.assertTrue(report["run_id"].startswith("run-"))

    def test_every_step_logs_a_replayable_screen(self):
        rows_xml = "".join(button(f"第{i}条视频的标题", y=300 + 40 * i, h=40) for i in range(40))
        page = with_private_row(screen(field("端侧推理"), node(y=300, h=1700, children=rows_xml)))
        self.start(page)
        self.device(launch_to=page)
        self.model('{"action":"swipe_up"}', '{"action":"swipe_up"}')
        report, rows = self.cli("查找端侧推理", APP, "--max-steps", "2", "--prompt-mode", "compact", "--history-vocab", "v3")
        self.assertEqual((400, 3), (report["max_prompt_tokens"], report["history_steps"]))
        frame = rows[1]["frame"]
        self.assertEqual(1, len(frame["history"]))  # as it was before this step
        ids = [e["id"] for e in frame["elements"] if e["id"] is not None]
        self.assertEqual(list(range(rows[1]["pruned_node_count"])), sorted(ids))
        self.assertGreater(len(frame["elements"]), len(ids))  # what the budget dropped is logged too
        self.assertEqual(rows[1]["raw_node_count"], len(ui_tree.parse(frame["raw_xml"])))
        self.assertEqual(["[redacted]"], [e["label"] for e in frame["elements"] if "edt" in e["flags"]])
        self.assertEqual(APP, report["final_frame"]["pkg"])
        self.steps.unlink()
        self.model('{"action":"swipe_up"}')
        report, rows = self.cli("查找", APP, "--max-steps", "1", "--no-frames")
        self.assertEqual((False, None), ("frame" in rows[0], report["final_frame"]))

    def test_default_step_cap(self):
        self.start(RESULTS)
        self.device(launch_to=RESULTS)
        self.model(*['{"action":"back"}'] * 30)
        self.assertEqual(15, self.cli("查找", APP)[0]["max_steps"])

    def test_bad_model_output_and_errors_stay_private(self):
        for output in (
            RuntimeError("password=hunter2 for user@example.com"),
            '{"action":"click","id":99,"password":"hunter2","class":"x","text":"13912345678"}',
            '<hierarchy><node text="zhangsan"',
            "身份证 11010119900307123X",
        ):
            with self.subTest(str(output)):
                self.steps.unlink(missing_ok=True)
                self.start(RESULTS)
                self.device(launch_to=RESULTS)
                self.model(output)
                _, rows = self.cli("查找", APP, "--max-steps", "1")
                self.assertEqual((1, None), (len(rows), rows[0]["runtime"]))
                self.assertEqual([], self.phone.calls)

    def test_voice_interruption_is_visible_in_the_log(self):
        control = VoiceTaskControl()
        control.start_plan(VoicePlan(app=APP, action="search", topic="推理", limit=1))
        self.start(RESULTS, guard=VoicePermissionAdapter(control))
        self.phone.effects["click"] = DETAIL
        with contextlib.redirect_stdout(io.StringIO()):
            report = self.loop(
                '{"action":"click","id":1}', (control.pause, '{"action":"back"}'), '{"action":"back"}',
                step_log_path=self.steps)
        self.assertEqual("stopped:permission_revoked", report["status"])
        self.assertEqual(1, len(self.phone.calls))
        rows = [json.loads(ln) for ln in self.steps.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([("yes", ""), ("no", "permission_revoked")],
                         [(r["runtime"]["dispatched"], r["runtime"]["error"]) for r in rows])

    def test_llm_gate_is_off_by_default(self):
        self.model()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            pf.main(["--goal", "x", "--runtime-adapter"])


class LogHelpers(unittest.TestCase):
    def test_sanitize_log_always_passes_review(self):
        for text in ("账号: zhangsan", "token=abc", '{"昵称": "zhangsan"}', "私信 你好", "<hierarchy", "a@b.com 13800138000", "普通文字"):
            with self.subTest(text):
                self.assertEqual([], review_sanitized({"x": sanitize_log(text)}))
                self.assertNotIn("zhangsan", sanitize_log(text))
        self.assertEqual("普通文字", sanitize_log("普通文字"))
        self.assertEqual({"cookie": "[redacted]", "cache_tokens": 5}, sanitize_log({"cookie": "c", "cache_tokens": 5}))

    def test_record_that_cannot_be_cleaned_is_withheld(self):
        record = {"run_id": "r", "step": 1, "parsed_action": {"class": "EditText", "text": "zhangsan"}}
        self.assertEqual({"run_id": "r", "step": 1, "log_withheld": ["unsanitized_input_text"]}, safe_log_record(record))

    def test_generated_run_id_never_looks_private(self):
        with mock.patch.object(pf.uuid, "uuid4", return_value=mock.Mock(hex="1" * 32)):
            self.assertEqual([], pii_hits(pf.new_run_id() + "-s01"))

    def test_telemetry_failures_and_text_are_dropped(self):
        self.assertEqual({}, pf._read_telemetry(None))
        self.assertEqual({"battery_pct": 80, "temperature_c": None},
                         pf._read_telemetry(lambda: {"battery_pct": 80, "temperature_c": None, "owner": "zhangsan"}))
        self.assertEqual({"error": "OSError"}, pf._read_telemetry(mock.Mock(side_effect=OSError("zhangsan"))))
        with mock.patch.object(ui_tree, "adb", side_effect=OSError), mock.patch.object(a11y_bridge, "ping", return_value=None):
            self.assertEqual({None}, set(device_telemetry.device_telemetry().values()))


if __name__ == "__main__":
    unittest.main()
