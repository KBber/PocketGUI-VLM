"""Fault-injection tests: real planner parser, a11y_runtime and permission_guard; fake bridge.

Nothing here talks to a phone. `chat` is scripted in the full-loop tests, and any use of adb fails.
"""

import contextlib
import io
import json
import unittest
from unittest import mock
from xml.sax.saxutils import quoteattr

import a11y_bridge
from scripts import exp_a11y_tree_planner as pf
import runtime_adapter as ra
import ui_tree
from permission_guard import PermissionGuard

APP = "com.example.video"
HOME = "com.example.launcher"
BROWSER = "com.example.browser"
W, H = 1080, 2400


def node(label="", *, y=0, h=100, x=0, w=1080, cls="TextView", rid="", pkg=APP, hint="", children="", **flags):
    attrs = {
        "package": pkg, "class": "android.widget." + cls, "resource-id": rid, "text": label,
        "content-desc": flags.pop("desc", ""), "hint": hint, "enabled": "true",
        "bounds": f"[{x},{y}][{x + w},{y + h}]",
        **{k: "true" for k, v in flags.items() if v},
    }
    return "<node " + " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items()) + f">{children}</node>"


def screen(*nodes):
    return "<hierarchy>" + "".join(nodes) + "</hierarchy>"


def button(label, **kw):
    return node(label, cls="Button", clickable=True, **kw)


def field(text="", **kw):
    kw = {"hint": "搜索内容", "rid": "app:id/query", "y": 100, **kw}
    return node(text, cls="EditText", clickable=True, editable=True, **kw)


def detail(state="未收藏", title="端侧推理教程", y=2000):
    return screen(node(title, y=300), button(state, rid="app:id/fav", y=y))


RESULTS = screen(node("搜索结果", y=100), button("端侧推理教程", y=500), button("模型量化入门", y=800))
DETAIL = detail()
SAVED = detail("已收藏")
SEARCH = screen(field(), button("搜索", y=300))
LAUNCHER = screen(button("示例视频", y=500, pkg=HOME), button("设置", y=800, pkg=HOME))
WEB = screen(node("网页", y=100, pkg=BROWSER), button("下载", y=500, pkg=BROWSER))


class FakeBridge:
    """Stands in for a11y_bridge. Matches targets like the phone service: package + label + bounds."""

    def __init__(self, xml):
        self.xml = xml
        self.calls = []       # every request that reached the phone
        self.effects = {}     # command -> new xml, or callable
        self.replies = {}     # command -> list of canned receipts, used first
        self.before = {}      # command -> callable, run when the request arrives

    def sent(self, *names):
        return [c for c in self.calls if not names or c[0] in names]

    def dump_xml(self, retries=3, windows="active", fresh=True, timeout=6.0):
        return self.xml

    def _run(self, name, *detail, find=None):
        self.calls.append((name, *detail))
        if name in self.before:
            self.before[name]()
        if self.replies.get(name):
            reply = dict(self.replies[name].pop(0))
            if reply.pop("lands", False):
                self._apply(name, detail)
            return {"ok": False, "performed": False, "changed": False, **reply}
        if find is not None and not find():
            return {"ok": False, "performed": False, "changed": False, "error": "stale_control"}
        old = self.xml
        self._apply(name, detail)
        return {"ok": True, "performed": True, "changed": self.xml != old, "error": None}

    def _apply(self, name, detail):
        effect = self.effects.get(name)
        if effect is not None:
            self.xml = effect(*detail) if callable(effect) else effect

    def _finder(self, pkg, label, bounds):
        def find():
            return 1 == sum(
                n.attr["package"] == pkg and n.bounds == tuple(bounds)
                and label in n.labels() + [n.attr.get("hint", "")]
                for n in ui_tree.parse(self.xml)
            )
        return find

    def click(self, package, label, bounds, **_):
        return self._run("click", label, find=self._finder(package, label, bounds))

    def focus(self, package, label, bounds, **_):
        return self._run("focus", label, find=self._finder(package, label, bounds))

    def set_text(self, package, label, bounds, text, **_):
        return self._run("set_text", text, find=self._finder(package, label, bounds))

    def scroll(self, package, direction="forward", *, label="", bounds=None, **_):
        return self._run("scroll", tuple(bounds) if bounds else None)

    def back(self, *, package="", **_):
        return self._run("back")


LOST = {"error": "timed out"}


class AdapterCase(unittest.TestCase):
    def start(self, xml, *, bookmark=True, enabled=True, target=APP, **kw):
        self.phone = FakeBridge(xml)
        for name in ("dump_xml", "click", "focus", "set_text", "scroll", "back"):
            self._patch(a11y_bridge, name, getattr(self.phone, name))
        no_adb = mock.Mock(side_effect=AssertionError("adb must not be used"))
        for module in (ui_tree, pf):
            self._patch(module, "adb", no_adb)
        self._patch(a11y_bridge, "request", no_adb)
        self.launches = []

        def launch(pkg):
            self.launches.append(pkg)
            self.phone.xml = RESULTS
            return True

        self.guard = PermissionGuard(bookmark_allowed=bookmark)
        self.adapter = ra.A11yRuntimeAdapter(self.guard, **{
            "target_package": target, "execution_enabled": enabled,
            "launch_fn": launch, "sleep_fn": lambda s: None, **kw,
        })

    def _patch(self, obj, name, value):
        p = mock.patch.object(obj, name, value)
        p.start()
        self.addCleanup(p.stop)

    def plan(self, action, **match):
        """Snapshot, prune and parse as the live loop does. `label` picks the element."""
        prep = self.adapter.prepare_step(ui_tree.parse(self.phone.xml))
        self.assertFalse(prep["stop"], prep["reason"])
        pkg = ui_tree.foreground_package(prep["nodes"])
        _, elements = pf.build_planner_messages(
            "目标", pkg, [], pf.prune_ui_tree(prep["nodes"], W, H))
        if "label" in match:
            ids = [e.idx for e in elements if match["label"] in e.label]
            self.assertEqual(1, len(ids), [e.label for e in elements])
            action = {**action, "id": ids[0]}
        parsed = pf.parse_action(json.dumps(action, ensure_ascii=False), elements)
        self.assertTrue(parsed["ok"], parsed["error"])
        return parsed["action"], elements, pkg

    def run_plan(self, plan):
        return self.adapter.execute_action(*plan, W, H)

    def do(self, action, **match):
        return self.run_plan(self.plan(action, **match))

    def click(self, label):
        return self.do({"action": "click"}, label=label)

    def loop(self, *outputs, goal="查找端侧推理教程", **kw):
        """Run the real task loop with scripted model output."""
        self.chat = mock.Mock(side_effect=[(o, {}, 0.0) for o in outputs])
        self._patch(pf, "chat", self.chat)
        self._patch(pf.time, "sleep", lambda s: None)
        self.stdout = io.StringIO()
        with contextlib.redirect_stdout(self.stdout):
            return pf.run_task_loop(
                goal, base_url="http://unused", max_steps=kw.pop("max_steps", len(outputs)),
                c09_adapter=self.adapter, **kw)


class ContractTests(AdapterCase):
    """The 15 checks listed in ADAPTER_CONTRACT.md, in order."""

    def test_01_tree_changes_during_inference(self):
        self.start(RESULTS)
        plan = self.plan({"action": "click"}, label="端侧推理教程")
        # An advert now occupies the old position and the target has moved down.
        self.phone.xml = screen(button("广告", y=500), button("端侧推理教程", y=900))
        self.phone.effects["click"] = DETAIL
        self.assertTrue(self.run_plan(plan)["ok"])
        self.assertEqual([("click", "端侧推理教程")], self.phone.calls)

        self.start(RESULTS)
        plan = self.plan({"action": "click"}, label="端侧推理教程")
        self.phone.xml = screen(button("广告", y=500))
        self.assertEqual("semantic_conflict", self.run_plan(plan)["error"])
        self.assertEqual([], self.phone.calls)

    def test_02_two_matching_nodes(self):
        self.start(RESULTS)
        plan = self.plan({"action": "click"}, label="端侧推理教程")
        self.phone.xml = screen(button("端侧推理教程", y=500), button("端侧推理教程", y=900))
        result = self.run_plan(plan)
        self.assertEqual("ambiguous_target", result["error"])
        self.assertEqual([], self.phone.calls)

    def test_03_shared_resource_id_on_parent(self):
        rows = screen(node(rid="app:id/row", y=400, h=600, cls="FrameLayout", clickable=True, children=(
            button("条目甲", rid="app:id/row", y=400) + button("条目乙", rid="app:id/row", y=600))))
        self.start(rows)
        self.phone.effects["click"] = DETAIL
        self.assertTrue(self.click("条目乙")["ok"])
        self.assertEqual([("click", "条目乙")], self.phone.calls)

        self.start(rows)
        plan = self.plan({"action": "click"}, label="条目乙")
        self.phone.xml = screen(button("条目丙", rid="app:id/row", y=600))
        self.assertEqual("semantic_conflict", self.run_plan(plan)["error"])
        self.assertEqual([], self.phone.calls)

    def test_04_timeout_after_dispatch(self):
        with self.subTest("tap landed: readback confirms it"):
            self.start(DETAIL)
            self.phone.replies["click"] = [{**LOST, "lands": True}]
            self.phone.effects["click"] = SAVED
            result = self.click("未收藏")
            self.assertEqual(("ok", "maybe", True), (result["outcome"], result["dispatched"], result["verified"]))
            self.assertEqual("readback_only", result["recovery"])
            self.assertEqual(1, len(self.phone.calls))
        with self.subTest("no visible effect: unknown, and a repeat proposal is refused"):
            self.start(DETAIL)
            self.phone.replies["click"] = [LOST]
            result = self.click("未收藏")
            self.assertEqual(("unknown", "maybe", False), (result["outcome"], result["dispatched"], result["ok"]))
            again = self.click("未收藏")
            self.assertEqual(("outcome_unknown", "no"), (again["error"], again["dispatched"]))
            self.assertEqual(1, len(self.phone.calls))
        with self.subTest("ordinary click"):
            self.start(RESULTS)
            self.phone.replies["click"] = [LOST]
            self.assertEqual("unknown", self.click("模型量化入门")["outcome"])
            self.assertEqual("outcome_unknown", self.click("模型量化入门")["error"])
            self.assertEqual(1, len(self.phone.calls))

    def test_05_bookmark_already_on(self):
        self.start(SAVED)
        result = self.click("已收藏")
        self.assertTrue(result["ok"] and result["verified"])
        self.assertEqual("already_in_state", result["recovery"])
        self.assertEqual([], self.phone.calls)

    def test_06_content_changes_before_bookmark(self):
        self.start(DETAIL)
        plan = self.plan({"action": "click"}, label="未收藏")
        self.phone.xml = detail(title="另一个视频")
        self.assertEqual("content_changed", self.run_plan(plan)["error"])
        self.assertEqual([], self.phone.calls)

    def test_07_revoked_before_dispatch(self):
        for revoke in ("revoke_all", "revoke_bookmark"):
            with self.subTest(revoke):
                self.start(DETAIL)
                plan = self.plan({"action": "click"}, label="未收藏")
                getattr(self.guard, revoke)()
                result = self.run_plan(plan)
                self.assertEqual("permission_revoked", result["error"])
                self.assertTrue(result["stop"])
                self.assertEqual([], self.phone.calls)
        with self.subTest("ordinary click planned under an older permission version"):
            self.start(RESULTS)
            plan = self.plan({"action": "click"}, label="模型量化入门")
            self.guard.revoke_bookmark()
            self.assertEqual("permission_revoked", self.run_plan(plan)["error"])
            self.assertEqual([], self.phone.calls)
        with self.subTest("bookmarking never allowed"):
            self.start(DETAIL, bookmark=False)
            self.assertEqual("permission_revoked", self.click("未收藏")["error"])
            self.assertEqual([], self.phone.calls)

    def test_08_revoked_mid_dispatch(self):
        with self.subTest("between focus and set_text"):
            self.start(SEARCH)
            self.phone.before["focus"] = self.guard.revoke_all
            result = self.do({"action": "type", "text": "推理"}, label="搜索内容")
            self.assertEqual("permission_revoked", result["error"])
            self.assertEqual(["focus"], [c[0] for c in self.phone.calls])
        with self.subTest("before the re-click after stale_control"):
            self.start(RESULTS)
            self.phone.replies["click"] = [{"error": "stale_control"}]
            self.phone.before["click"] = self.guard.revoke_all
            self.assertEqual("permission_revoked", self.click("模型量化入门")["error"])
            self.assertEqual(1, len(self.phone.calls))
        with self.subTest("next step does not start"):
            self.assertEqual("permission_revoked", self.adapter.prepare_step(ui_tree.parse(RESULTS))["reason"])

    def test_09_unknown_or_blocked_action(self):
        self.start(RESULTS)
        self.assertFalse(pf.parse_action('{"action":"purchase","id":0}', 1)["ok"])
        self.adapter.prepare_step(ui_tree.parse(RESULTS))
        self.assertEqual("unknown_action", self.adapter.execute_action({"action": "purchase"}, [], APP, W, H)["error"])
        for label in ("评论 33", "发送", "私信", "+ 关注", "立即购买", "提交订单", "Follow", "Buy now"):
            with self.subTest(label):
                self.start(screen(node("标题", y=100), button(label, y=500)))
                self.assertEqual("blocked_action", self.click(label)["error"])
                self.assertEqual([], self.phone.calls)
        with self.subTest("comment box"):
            self.start(screen(node("标题", y=100), field(hint="说点什么")))
            result = self.do({"action": "type", "text": "你好"}, label="说点什么")
            self.assertEqual("blocked_action", result["error"])
            self.assertEqual([], self.phone.calls)

    def test_10_duplicate_proposal(self):
        self.start(RESULTS)
        self.phone.effects["click"] = DETAIL
        plan = self.plan({"action": "click"}, label="端侧推理教程")
        self.assertTrue(self.run_plan(plan)["ok"])
        self.assertEqual("duplicate_action", self.run_plan(plan)["error"])
        self.assertEqual(1, len(self.phone.calls))

    def test_11_type_does_not_submit(self):
        self.start(SEARCH)
        self.phone.effects["set_text"] = lambda text: screen(field(text), button("搜索", y=300))
        result = self.do({"action": "type", "text": "端侧推理"}, label="搜索内容")
        self.assertTrue(result["ok"] and result["verified"])
        self.assertEqual(["focus", "set_text"], [c[0] for c in self.phone.calls])

    def test_12_sensitive_text_readback_and_logs(self):
        phone_number = "13800138000"
        self.start(SEARCH)
        self.phone.effects["set_text"] = lambda text: screen(field(text), button("搜索", y=300))
        _, elements, _ = self.plan({"action": "back"})
        idx = next(e.idx for e in elements if e.editable)
        report = self.loop(
            json.dumps({"action": "type", "id": idx, "text": phone_number}), goal=f"搜索 {phone_number}")
        self.assertEqual("ok", report["steps"][0]["runtime"]["outcome"])
        self.assertTrue(report["steps"][0]["runtime"]["verified"])
        self.assertIn(("set_text", phone_number), self.phone.calls)
        self.assertNotIn(phone_number, json.dumps(report, ensure_ascii=False) + self.stdout.getvalue())

    def test_13_back_on_home(self):
        with self.subTest("recovery skips back and relaunches"):
            self.start(LAUNCHER)
            prep = self.adapter.prepare_step(ui_tree.parse(LAUNCHER))
            self.assertFalse(prep["stop"])
            self.assertEqual([APP], self.launches)
            self.assertEqual([], self.phone.calls)
        with self.subTest("planner back is not sent, and the loop is bounded"):
            self.start(LAUNCHER, target="")
            report = self.loop(*['{"action":"back"}'] * 10)
            self.assertEqual("stopped:consecutive_failures", report["status"])
            self.assertEqual(3, self.chat.call_count)
            self.assertEqual([], self.phone.calls)

    def test_14_done_without_evidence(self):
        done = '{"action":"done","result":"已收藏端侧推理教程"}'
        self.start(DETAIL)
        report = self.loop(done, goal="收藏端侧推理教程")
        self.assertEqual("max_steps_exceeded", report["status"])
        with self.subTest("saved item differs from the one bookmarked"):
            self.start(DETAIL)
            self.phone.effects["click"] = SAVED
            self.assertTrue(self.click("未收藏")["verified"])
            ctx = {"goal": "收藏端侧推理教程", "result": "已收藏端侧推理教程"}
            self.assertEqual((True, "ok"), self.adapter.verify_done(ctx))
            self.phone.xml = detail("已收藏", title="推理教程合集")
            self.assertEqual((False, "content_changed"), self.adapter.verify_done(ctx))
        with self.subTest("claimed version is not on screen"):
            self.start(screen(node("Android 版本", y=100), node("14", y=300)))
            ctx = {"goal": "查看系统版本", "result": "Android 15"}
            self.assertFalse(self.adapter.verify_done(ctx)[0])
            self.assertTrue(self.adapter.verify_done({**ctx, "result": "Android 14"})[0])

    def test_15_gate_unset(self):
        self.start(RESULTS, enabled=False)
        report = self.loop('{"action":"back"}')
        self.assertEqual("stopped:execution_disabled", report["status"])
        self.chat.assert_not_called()
        self.assertEqual([], self.phone.calls)


class RecoveryAndHistoryTests(AdapterCase):
    def test_wrong_app_ladder_order(self):
        self.start(WEB)
        self.phone.effects["back"] = RESULTS
        self.assertFalse(self.adapter.prepare_step(ui_tree.parse(WEB))["stop"])
        self.assertEqual(([("back",)], []), (self.phone.calls, self.launches))

        self.start(WEB)  # back has no effect
        self.assertFalse(self.adapter.prepare_step(ui_tree.parse(WEB))["stop"])
        self.assertEqual(([("back",)], [APP]), (self.phone.calls, self.launches))

    def test_ladder_does_not_repeat_without_progress(self):
        self.start(WEB)
        self.adapter.prepare_step(ui_tree.parse(WEB))
        self.phone.xml = WEB
        prep = self.adapter.prepare_step(ui_tree.parse(WEB))
        self.assertEqual((True, "wrong_app"), (prep["stop"], prep["reason"]))
        self.assertEqual(([("back",)], [APP]), (self.phone.calls, self.launches))

    def test_revocation_during_recovery_blocks_relaunch(self):
        self.start(WEB)
        self.phone.before["back"] = self.guard.revoke_all
        self.assertEqual("permission_revoked", self.adapter.prepare_step(ui_tree.parse(WEB))["reason"])
        self.assertEqual([], self.launches)

    def test_empty_tree_never_sends_back(self):
        self.start("", target="")
        self.assertEqual("empty_tree", self.adapter.prepare_step([])["reason"])
        self.assertEqual([], self.phone.calls)

    def test_blank_search_box_is_missing_identity(self):
        self.start(screen(node("首页推荐", y=300), field(hint="")))
        result = self.do({"action": "type", "text": "推理"}, label="输入框")
        self.assertEqual("missing_identity", result["error"])
        self.assertEqual([], self.phone.calls)

    def test_scroll_ambiguity_has_no_swipe_fallback(self):
        pager = dict(cls="ViewPager", scrollable=True, y=200, h=1800)
        self.start(screen(node("标题", y=0), node(**pager), node(**pager)))
        self.assertEqual("ambiguous_target", self.do({"action": "swipe_up"})["error"])
        self.assertEqual([], self.phone.calls)

    def test_result_card_with_comment_count_is_clickable(self):
        card = node(y=400, h=400, cls="FrameLayout", clickable=True, children=(
            node("端侧推理教程", y=400) + node("作者甲", y=500) + node("收藏 12", y=600) + node("评论 33", y=700)))
        self.start(screen(card))
        self.phone.effects["click"] = DETAIL
        self.assertTrue(self.click("端侧推理教程")["ok"])

    def test_bookmark_with_unclear_state_is_not_tapped(self):
        for label in ("收藏", "Save", "Bookmark"):
            with self.subTest(label):
                self.start(detail(label))
                self.assertEqual("favorite_unknown", self.click(label)["error"])
                self.assertEqual([], self.phone.calls)

    def test_full_loop_bookmarks_once_and_finishes(self):
        self.start(DETAIL)
        self.phone.effects["click"] = SAVED
        fav = next(e.idx for e in pf.prune_ui_tree(ui_tree.parse(DETAIL), W, H) if e.clickable)
        report = self.loop(
            json.dumps({"action": "click", "id": fav}),
            '{"action":"done","result":"已收藏端侧推理教程"}', goal="收藏端侧推理教程")
        self.assertEqual("done", report["status"])
        self.assertEqual([("click", "未收藏")], self.phone.calls)

    def test_loop_history_uses_trained_strings(self):
        self.start(screen(node("首页推荐", y=300), field(hint="")))
        outputs = ('{"action":"type","id":0,"text":"推理"}', '{"action":"done","result":"完成"}', '{"action":"back"}')
        for vocab, first, second in (
            ("v2", "error(ambiguous_target)", "error(done_rejected:em…)"),
            ("v3", "error(missing_identity)", "error(done_rejected:missing_task_evidence)"),
        ):
            with self.subTest(vocab):
                self.start(self.phone.xml)
                self.loop(*outputs, history_vocab=vocab)
                prompt = self.chat.call_args.kwargs["messages"][1]["content"]
                self.assertIn(first, prompt)
                self.assertIn(second, prompt)

    def test_every_v2_error_is_a_trained_string(self):
        trained = {"stale_control", "ambiguous_target", "done_rejected:em…"}
        codes = [*pf.HISTORY_ERROR_V2, "wrong_app:com.x", "done_rejected:save_not_verified", "TimeoutError", ""]
        for code in codes:
            line = pf.format_history_entry(1, {"action": "done"}, "error", error=pf.normalize_history_error(code))
            self.assertIn(line.removeprefix("1:done->error(").removesuffix(")"), trained, code)

    def test_launch_uses_explicit_component_only(self):
        self.start(RESULTS)
        adb = mock.Mock(return_value=f"priority=0\n{APP}/.Main\n".encode())
        self._patch(ui_tree, "adb", adb)
        self.assertTrue(ra.launch_package(APP))
        self.assertEqual(("shell", "am", "start", "-n", f"'{APP}/.Main'"), adb.call_args.args)
        adb.reset_mock()
        self.assertFalse(ra.launch_package("com.x; reboot"))
        adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
