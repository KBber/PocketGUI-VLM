"""Offline unit tests for Direction 1: `a11y_executor`, live Hybrid bridge, C07 gate, demo & social a11y wiring."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_executor
from a11y_executor import (
    A11yActionRejected,
    A11yReceiptUncertain,
    A11ySession,
    resolve_click_at_point,
    resolve_click_for_node,
)
import demo_auto_tap
import hybrid_agent
from hybrid_intent import C07GateError, Utterance, make_c07_http_router, route, verify_c07_gate
import social_agent
from task_agent import HOME, SETTINGS
from ui_tree import parse


class TestA11yExecutorIdentity(unittest.TestCase):
    def test_composite_clickable_row_resolves_parent_bounds_and_child_label(self):
        xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="设置" clickable="false" enabled="true" bounds="[0,0][400,80]"/>'
            f'<node package="{SETTINGS}" text="" clickable="true" enabled="true" bounds="[0,100][1080,260]">'
            f'  <node package="{SETTINGS}" text="我的设备" clickable="false" enabled="true" bounds="[60,140][320,220]"/>'
            "</node>"
            "</hierarchy>"
        )
        nodes = parse(xml)
        pkg, label, bounds = resolve_click_at_point(nodes, 540, 180, 1080, 2400)
        self.assertEqual((pkg, label, bounds), (SETTINGS, "我的设备", (0, 100, 1080, 260)))

        # Passing the inner TextView to resolve_click_for_node also binds to the clickable parent row
        child_node = [n for n in nodes if n.attr.get("text") == "我的设备"][0]
        self.assertEqual(
            resolve_click_for_node(child_node, nodes, 1080, 2400),
            (SETTINGS, "我的设备", (0, 100, 1080, 260)),
        )

    def test_rejects_duplicate_mixed_password_and_non_clickable_before_dispatch(self):
        dup_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="开关" clickable="true" enabled="true" bounds="[800,100][1000,180]"/>'
            f'<node package="{SETTINGS}" text="开关" clickable="true" enabled="true" bounds="[800,300][1000,380]"/>'
            "</hierarchy>"
        )
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_at_point(parse(dup_xml), 900, 140, 1080, 2400)
        self.assertEqual(ctx.exception.reason, "ambiguous_target")

        mixed_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="我的设备" clickable="true" enabled="true" bounds="[0,100][400,200]"/>'
            '<node package="evil.overlay" text="确定" clickable="true" enabled="true" bounds="[0,300][400,400]"/>'
            "</hierarchy>"
        )
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_at_point(parse(mixed_xml), 200, 150, 1080, 2400)
        self.assertEqual(ctx.exception.reason, "mixed_window")

        pwd_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="输入密码" password="true" clickable="true" enabled="true" bounds="[0,100][400,200]"/>'
            "</hierarchy>"
        )
        with self.assertRaises(A11yActionRejected) as ctx:
            resolve_click_at_point(parse(pwd_xml), 200, 150, 1080, 2400)
        self.assertEqual(ctx.exception.reason, "password_blocked")

    def test_unconfirmed_receipt_not_repeated_and_timeout_never_calls_adb(self):
        xml = (
            "<hierarchy>"
            f'<node package="{HOME}" text="设置" clickable="true" enabled="true" bounds="[0,100][200,300]"/>'
            "</hierarchy>"
        )
        session = A11ySession(1080, 2400)
        with patch("a11y_bridge.dump_xml", return_value=xml), \
                patch("a11y_bridge.click", return_value={"ok": True, "performed": True, "changed": False, "status": "unconfirmed"}) as m_click, \
                patch("ui_tree.adb") as m_adb:
            session.read_nodes()
            res = session.tap_xy(100, 200)
            self.assertEqual(res["status"], "unconfirmed")
            m_click.assert_called_once_with(HOME, "设置", (0, 100, 200, 300), readback=False, non_editable=True)
            m_adb.assert_not_called()

        with patch("a11y_bridge.click", return_value={"ok": False, "performed": False, "error": "timed out"}) as m_click, \
                patch("ui_tree.adb") as m_adb:
            with self.assertRaises(A11yReceiptUncertain):
                session.tap_xy(100, 200)
            m_click.assert_called_once()
            m_adb.assert_not_called()


class TestHybridLiveA11yAndC07Gate(unittest.TestCase):
    def test_live_a11y_bridge_executes_clock_and_scroll_version_without_adb_input(self):
        home_xml = f'<hierarchy><node package="{HOME}" text="设置" clickable="true" enabled="true" bounds="[40,200][240,400]"/></hierarchy>'
        settings_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="设置" clickable="false" enabled="true" bounds="[0,0][400,80]"/>'
            f'<node package="{SETTINGS}" text="我的设备" clickable="true" enabled="true" bounds="[0,120][1080,260]"/>'
            "</hierarchy>"
        )
        about_top_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="我的设备" clickable="false" enabled="true" bounds="[0,0][400,80]"/>'
            f'<node package="{SETTINGS}" text="" scrollable="true" clickable="false" enabled="true" bounds="[0,100][1080,2200]"/>'
            "</hierarchy>"
        )
        about_scrolled_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="我的设备" clickable="false" enabled="true" bounds="[0,0][400,80]"/>'
            f'<node package="{SETTINGS}" text="全部参数与信息" clickable="true" enabled="true" bounds="[0,900][1080,1060]"/>'
            "</hierarchy>"
        )
        version_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="全部参数与信息" clickable="false" enabled="true" bounds="[0,0][500,80]"/>'
            f'<node package="{SETTINGS}" text="OS版本 3.0.310.0.WMCCNXM" clickable="false" enabled="true" bounds="[0,400][800,500]"/>'
            "</hierarchy>"
        )
        state = {"xml": home_xml}
        clicks = []
        scrolls = []

        def fake_dump(**kwargs):
            return state["xml"]

        def fake_click(pkg, label, bounds, **kwargs):
            clicks.append((pkg, label, bounds))
            if (pkg, label) == (HOME, "设置"):
                state["xml"] = settings_xml
                return {"ok": True, "performed": True, "changed": True}
            if (pkg, label) == (SETTINGS, "我的设备"):
                state["xml"] = about_top_xml
                # Simulate unconfirmed receipt: screen changed, must NOT re-click!
                return {"ok": True, "performed": True, "changed": False, "status": "unconfirmed"}
            if (pkg, label) == (SETTINGS, "全部参数与信息"):
                state["xml"] = version_xml
                return {"ok": True, "performed": True, "changed": True}
            return {"ok": False, "performed": False, "error": "target_missing"}

        def fake_scroll(pkg, direction, **kwargs):
            scrolls.append((pkg, direction, kwargs.get("bounds")))
            state["xml"] = about_scrolled_xml
            return {"ok": True, "performed": True, "changed": True}

        with patch("a11y_bridge.dump_xml", side_effect=fake_dump), \
                patch("a11y_bridge.click", side_effect=fake_click), \
                patch("a11y_bridge.scroll", side_effect=fake_scroll), \
                patch("ui_tree.adb") as m_adb:
            bridge = hybrid_agent.live_a11y_bridge(1080, 2400)
            res = hybrid_agent.run(Utterance("帮我查一下安桌版本", "asr"), bridge, poll_interval=0)
            self.assertEqual(res["status"], "ok")
            self.assertIn("3.0.310.0.WMCCNXM", res["value"])
            self.assertEqual(len(clicks), 3)
            self.assertEqual(len(scrolls), 1)
            m_adb.assert_not_called()

    def test_c07_gate_verification_blocks_forged_or_failing_reports_and_unlocks_valid_report(self):
        bench = ROOT / "eval" / "e0_benchmark.jsonl"
        real_sha = hashlib.sha256(bench.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            # 1. Missing files
            with self.assertRaises(C07GateError):
                verify_c07_gate(rdir, benchmark_path=bench)

            # 2. Wrong dataset hash (e.g. evaluated on smoke dataset)
            (rdir / "run.json").write_text(json.dumps({"model_tag": "router-1.5b", "dataset_sha256": "deadbeef"}), encoding="utf-8")
            (rdir / "summary.json").write_text(json.dumps({
                "overall": {"negative_n": 180, "errors": 0, "false_accept_ci95_upper": 0.0165, "c07_gate_pass": True}
            }), encoding="utf-8")
            with self.assertRaises(C07GateError) as ctx:
                verify_c07_gate(rdir, benchmark_path=bench)
            self.assertEqual(str(ctx.exception), "dataset_sha256_mismatch")

            # 3. Correct dataset hash, but CI95 upper > 0.02 (gate failed)
            (rdir / "run.json").write_text(json.dumps({"model_tag": "router-1.5b", "dataset_sha256": real_sha}), encoding="utf-8")
            (rdir / "summary.json").write_text(json.dumps({
                "overall": {"negative_n": 180, "errors": 0, "false_accept_ci95_upper": 0.0261, "c07_gate_pass": False}
            }), encoding="utf-8")
            with self.assertRaises(C07GateError) as ctx:
                verify_c07_gate(rdir, benchmark_path=bench)
            self.assertEqual(str(ctx.exception), "c07_gate_failed")

            # 4. CLI rejects failing report cleanly without touching ADB or LLM server
            argv = ["hybrid_agent.py", "--instruction", "打开秒表", "--use-llm", "--c07-report", str(rdir)]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out, \
                    patch("llm_client.chat") as m_chat, patch("ui_tree.adb") as m_adb:
                rc = hybrid_agent.main()
                self.assertEqual(rc, 2)
                payload = json.loads(out.getvalue())
                self.assertEqual((payload["status"], payload["reason"]), ("reject", "c07_gate_closed"))
                m_chat.assert_not_called()
                m_adb.assert_not_called()

            # 5. Valid passing C07 report unlocks HTTP router (agree -> ok, veto -> model_rejected)
            (rdir / "summary.json").write_text(json.dumps({
                "overall": {"negative_n": 180, "errors": 0, "false_accept_ci95_upper": 0.0165, "c07_gate_pass": True}
            }), encoding="utf-8")
            router = make_c07_http_router(rdir, benchmark_path=bench, expected_model_tag="router-1.5b")
            with patch("llm_client.chat", return_value=('{"id": 1}', {}, 0.02)) as m_chat:
                intent = route(Utterance("打开秒表"), use_llm=True, router=router)
                self.assertEqual((intent.status, intent.goal), ("ready", "stopwatch"))
                m_chat.assert_called_once()

            # Unsafe commands are still rejected by rules BEFORE calling the unlocked LLM
            with patch("llm_client.chat") as m_chat:
                intent_bad = route(Utterance("打开秒表然后转账100元"), use_llm=True, router=router)
                self.assertEqual(intent_bad.status, "reject")
                m_chat.assert_not_called()


class TestDemoAndSocialA11yWiring(unittest.TestCase):
    def test_demo_run_goal_a11y_never_calls_uiautomator_or_adb_input(self):
        menu_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="设置" clickable="false" enabled="true" bounds="[0,0][400,80]"/>'
            f'<node package="{SETTINGS}" text="我的设备" clickable="true" enabled="true" bounds="[0,100][1080,220]"/>'
            "</hierarchy>"
        )
        ver_xml = (
            "<hierarchy>"
            f'<node package="{SETTINGS}" text="我的设备" clickable="false" enabled="true" bounds="[0,0][400,80]"/>'
            f'<node package="{SETTINGS}" text="Android 版本 16" clickable="false" enabled="true" bounds="[0,500][600,600]"/>'
            "</hierarchy>"
        )
        state = {"xml": menu_xml}

        def fake_click(pkg, label, bounds, **kwargs):
            state["xml"] = ver_xml
            return {"ok": True, "performed": True, "changed": True}

        args = types.SimpleNamespace(
            goal="查看系统版本",
            instruction="",
            execute=True,
            use_llm=False,
            nav_retries=1,
            ui_backend="a11y",
        )
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: state["xml"]), \
                patch("a11y_bridge.click", side_effect=fake_click) as m_click, \
                patch("ui_tree.dump_uiautomator") as m_uia, \
                patch("ui_tree.adb") as m_adb, \
                redirect_stdout(io.StringIO()) as out:
            rc = demo_auto_tap.run_goal(args, 1080, 2400)
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["ui_backend"], "a11y")
            m_click.assert_called_once_with(SETTINGS, "我的设备", (0, 100, 1080, 220), readback=False, non_editable=True)
            m_uia.assert_not_called()
            m_adb.assert_not_called()

    def test_social_agent_a11y_save_back_scroll_and_nonclickable_card_guard(self):
        pkg = social_agent.APP_PACKAGE_MAP["抖音"]

        def feed_xml(saved: bool, with_comment: bool = False) -> str:
            fav = "已选中，收藏26，按钮" if saved else "未选中，收藏25，按钮"
            sel = "true" if saved else "false"
            extra = ""
            if with_comment:
                extra = (
                    f'<node package="{pkg}" text="共128条评论" clickable="false" enabled="true" bounds="[40,900][400,960]"/>'
                    f'<node package="{pkg}" class="android.widget.EditText" text="" focused="false" clickable="true" enabled="true" bounds="[40,2100][900,2260]"/>'
                )
            return (
                "<hierarchy>"
                f'<node package="{pkg}" scrollable="true" clickable="false" enabled="true" bounds="[0,0][1080,2400]"/>'
                f'<node package="{pkg}" text="@极客实测" clickable="false" enabled="true" bounds="[40,1750][360,1810]"/>'
                f'<node package="{pkg}" text="端侧大模型Adreno加速实测" clickable="false" enabled="true" bounds="[40,1830][820,1950]"/>'
                f'<node package="{pkg}" content-desc="{fav}" selected="{sel}" clickable="true" enabled="true" bounds="[920,1480][1060,1620]"/>'
                f"{extra}</hierarchy>"
            )

        # 1. Comment recovery via a11y_bridge.back + page scroll via a11y_bridge.scroll
        pages = iter([feed_xml(False, True), feed_xml(False, True), feed_xml(False, False)])
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(pages)), \
                patch("a11y_bridge.back", return_value={"ok": True, "performed": True, "changed": True}) as m_back, \
                patch("social_agent.time.sleep"), \
                patch("social_agent.adb") as m_adb:
            nodes, ev = social_agent._browse_page(pkg, 1080, 2400, dry_run=False, ui_backend="a11y")
            self.assertEqual(ev, "comment_recovered")
            self.assertTrue(nodes)
            m_back.assert_called_once_with(package=pkg, readback=False)
            m_adb.assert_not_called()

        with patch("a11y_bridge.scroll", return_value={"ok": True, "performed": True, "changed": True}) as m_scroll, \
                patch("social_agent.adb") as m_adb:
            ok_adv, msg_adv = social_agent._advance_page(nodes, pkg, 1080, 2400, dry_run=False, ui_backend="a11y")
            self.assertTrue(ok_adv)
            self.assertEqual(msg_adv, "a11y_scrolled")
            m_scroll.assert_called_once_with(pkg, "forward", bounds=(0, 0, 1080, 2400), readback=False)
            m_adb.assert_not_called()

        # 2. Save current item under unconfirmed a11y click -> clicks ONCE, reads back saved, zero adb tap
        adapter = social_agent.get_adapter(pkg)
        initial_nodes = parse(feed_xml(False))
        item = adapter.parse_feed_item(initial_nodes, 1080, 2400)
        dec = social_agent.find_save_button(initial_nodes, 1080, 2400)
        save_frames = iter([feed_xml(False), feed_xml(True)])
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(save_frames)), \
                patch("a11y_bridge.click", return_value={"ok": True, "performed": True, "changed": False, "status": "unconfirmed"}) as m_click, \
                patch("social_agent.time.sleep"), \
                patch("social_agent.adb") as m_adb:
            outcome = social_agent.save_current_item(item, pkg, dec, 1080, 2400, dry_run=False, ui_backend="a11y")
            self.assertEqual(outcome, "saved")
            m_click.assert_called_once_with(pkg, "未选中，收藏25，按钮", (920, 1480, 1060, 1620), readback=False, non_editable=True)
            m_adb.assert_not_called()

        # 3. Non-clickable card in a11y mode refuses raw coordinate tap
        xhs_xml = (
            '<hierarchy><node package="com.xingin.xhs" clickable="false" enabled="true" '
            'content-desc="笔记 端侧模型实测 来自作者A 10赞" bounds="[13,242][534,1163]"/></hierarchy>'
        )
        xhs_nodes = parse(xhs_xml)
        with patch("a11y_bridge.click") as m_click, patch("social_agent.adb") as m_adb:
            ok_c, reason_c = social_agent._click_node(
                xhs_nodes[0], xhs_nodes, "com.xingin.xhs", 1080, 2400, dry_run=False, ui_backend="a11y",
            )
            self.assertFalse(ok_c)
            self.assertEqual(reason_c, "a11y_not_clickable")
            m_click.assert_not_called()
            m_adb.assert_not_called()


if __name__ == "__main__":
    unittest.main()
