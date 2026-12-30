"""Offline tests for Session B readiness fixes:
- Bridge v0.3.1 native `ime_enter` (ACTION_IME_ENTER) client + runtime + adapter wiring
- Xiaohongshu EditText label-prefix readback ("搜索, " -> "搜索, 端侧大模型") without weakening exactness
- Controlled read-only `tools/a11y_tree_kit.py --live` capture with mandatory PII audit
- `eval/bench_b04_prefill_ablation.py` Windows `--adb-forwarded-phone` guard
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import a11y_bridge
import a11y_runtime
from a11y_sanitize import assert_record_clean, pii_hits
from eval.bench_b04_prefill_ablation import verify_adb_forwarded_phone
from permission_guard import PermissionGuard
from runtime_adapter import A11yRuntimeAdapter
from tests.test_a11y_actions import BridgeCase
from tools.a11y_tree_kit import capture_live_session, replay
from ui_tree import parse

PKG = "com.ss.android.ugc.aweme"
XHS = "com.xingin.xhs"


def _xml(body: str) -> str:
    return f"<hierarchy>{body}</hierarchy>"


class TestImeEnterBridgeAndRuntime(BridgeCase):
    def test_bridge_ime_enter_encodes_without_adb(self):
        fake = self.phone({
            "ime_enter": [({"ok": True, "performed": True, "changed": True, "action_id": "enter001"}, b"")],
        })
        with patch("ui_tree.adb") as adb:
            row = a11y_bridge.ime_enter(PKG, "端侧大模型", (121, 132, 782, 242), action_id="enter001")
        self.assertTrue(row["ok"])
        self.assertTrue(row["performed"])
        self.assertEqual(len(fake.requests), 1)
        self.assertTrue(fake.requests[0].startswith("ime_enter "))
        self.assertIn("bounds=%5B121%2C132%5D%5B782%2C242%5D", fake.requests[0])
        adb.assert_not_called()

    def test_bridge_ime_enter_unknown_command_never_falls_back(self):
        self.phone({
            "ime_enter": [({"ok": False, "performed": False, "error": "unknown_command", "action_id": "old00001"}, b"")],
        })
        with patch("ui_tree.adb") as adb:
            row = a11y_bridge.ime_enter(PKG, "端侧大模型", (121, 132, 782, 242), action_id="old00001")
        self.assertFalse(row["ok"])
        self.assertEqual(row["error"], "unknown_command")
        adb.assert_not_called()

    def test_execute_ime_enter_verified_and_gated(self):
        before_xml = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" resource-id="{PKG}:id/et_search_kw" '
            'text="端侧大模型" editable="true" clickable="true" focused="true" enabled="true" bounds="[121,132][782,242]"/>'
        )
        after_xml = _xml(
            f'<node package="{PKG}" class="android.widget.TextView" text="综合" clickable="true" enabled="true" bounds="[40,260][180,340]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" text="视频" clickable="true" enabled="true" bounds="[200,260][340,340]"/>'
        )
        nodes = parse(before_xml)
        field = nodes[0]

        # Gate denial blocks dispatch completely
        with patch("a11y_bridge.ime_enter") as mock_enter:
            denied = a11y_runtime.execute_ime_enter(
                field, nodes, 1080, 2400, expected_pkg=PKG,
                dump_fn=lambda: after_xml, gate=lambda: "permission_revoked",
            )
        self.assertFalse(denied["performed"])
        self.assertEqual(denied["error"], "permission_revoked")
        mock_enter.assert_not_called()

        # Allowed dispatch verifies page navigation
        with patch("a11y_bridge.ime_enter", return_value={"ok": True, "performed": True, "changed": True, "action_id": "enter002"}):
            res = a11y_runtime.execute_ime_enter(
                field, nodes, 1080, 2400, expected_pkg=PKG, dump_fn=lambda: after_xml,
            )
        self.assertTrue(res["performed"])
        self.assertTrue(res["verified"])
        self.assertIsNone(res["error"])

    def test_execute_ime_enter_lost_receipt_is_readback_only(self):
        before_xml = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" resource-id="{PKG}:id/et_search_kw" '
            'text="端侧大模型" editable="true" clickable="true" focused="true" enabled="true" bounds="[121,132][782,242]"/>'
        )
        nodes = parse(before_xml)
        with patch("a11y_bridge.ime_enter", return_value={"ok": False, "performed": False, "changed": False, "error": "timed out"}):
            res = a11y_runtime.execute_ime_enter(
                nodes[0], nodes, 1080, 2400, expected_pkg=PKG, dump_fn=lambda: before_xml,
            )
        self.assertIsNone(res["performed"])
        self.assertEqual(res["recovery"], "readback_only")
        self.assertFalse(res["retryable"])


class TestXhsPrefixReadback(unittest.TestCase):
    def test_xhs_label_prefix_preserved_verifies_true(self):
        before_xml = _xml(
            f'<node package="{XHS}" class="android.widget.EditText" resource-id="{XHS}:id/0_resource_name_obfuscated" '
            'text="搜索, " editable="true" clickable="true" focused="true" enabled="true" bounds="[166,132][776,253]"/>'
        )
        after_xml = _xml(
            f'<node package="{XHS}" class="android.widget.EditText" resource-id="{XHS}:id/0_resource_name_obfuscated" '
            'text="搜索, 端侧大模型" editable="true" clickable="true" focused="true" enabled="true" bounds="[166,132][777,253]"/>'
        )
        nodes = parse(before_xml)
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True, "action_id": "foc00001"}), \
             patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True, "action_id": "set00001"}):
            res = a11y_runtime.execute_input(nodes[0], nodes, "端侧大模型", 1080, 2400, expected_pkg=XHS, dump_fn=lambda: after_xml)
        self.assertTrue(res["performed"])
        self.assertTrue(res["verified"])
        self.assertIsNone(res["error"])

    def test_extra_suffix_and_non_prefix_overwrite_still_fail(self):
        # 1. XHS prefix + extra trailing garbage must still fail
        before_xhs = _xml(
            f'<node package="{XHS}" class="android.widget.EditText" text="搜索, " '
            'editable="true" clickable="true" enabled="true" bounds="[166,132][776,253]"/>'
        )
        after_bad = _xml(
            f'<node package="{XHS}" class="android.widget.EditText" text="搜索, 端侧大模型123" '
            'editable="true" clickable="true" enabled="true" bounds="[166,132][777,253]"/>'
        )
        nodes = parse(before_xhs)
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True, "action_id": "foc00002"}), \
             patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True, "action_id": "set00002"}):
            res = a11y_runtime.execute_input(nodes[0], nodes, "端侧大模型", 1080, 2400, expected_pkg=XHS, dump_fn=lambda: after_bad)
        self.assertFalse(res["verified"])

        # 2. Overwriting plain old query "旧词" with "新词" must NOT accept "旧词新词"
        before_old = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" text="旧词" '
            'editable="true" clickable="true" enabled="true" bounds="[100,100][700,200]"/>'
        )
        after_concat = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" text="旧词新词" '
            'editable="true" clickable="true" enabled="true" bounds="[100,100][700,200]"/>'
        )
        old_nodes = parse(before_old)
        with patch("a11y_bridge.focus", return_value={"ok": True, "performed": True, "changed": True, "action_id": "foc00003"}), \
             patch("a11y_bridge.set_text", return_value={"ok": True, "performed": True, "changed": True, "action_id": "set00003"}):
            res2 = a11y_runtime.execute_input(old_nodes[0], old_nodes, "新词", 1080, 2400, expected_pkg=PKG, dump_fn=lambda: after_concat)
        self.assertFalse(res2["verified"])


class TestAdapterDouyinImeEnter(unittest.TestCase):
    def _douyin_typed_xml(self) -> str:
        return _xml(
            f'<node package="{PKG}" class="android.widget.EditText" resource-id="{PKG}:id/et_search_kw" '
            'text="端侧大模型" editable="true" clickable="true" focused="true" enabled="true" bounds="[121,132][782,242]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" resource-id="{PKG}:id/4p=" '
            'text="搜索" clickable="false" enabled="true" bounds="[882,121][1036,253]"/>'
            f'<node package="{PKG}" class="android.view.ViewGroup" resource-id="{PKG}:id/ee7" '
            'clickable="true" enabled="true" bounds="[0,253][1080,374]">'
            f'<node package="{PKG}" class="android.widget.TextView" text="端侧大模型" clickable="false" enabled="true" bounds="[40,280][400,340]"/>'
            '</node>'
        )

    def _results_xml(self) -> str:
        return _xml(
            f'<node package="{PKG}" class="android.widget.TextView" text="视频" clickable="true" enabled="true" bounds="[200,260][340,340]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" text="端侧大模型实测" clickable="true" enabled="true" bounds="[40,400][520,900]"/>'
        )

    def test_douyin_suggestion_ambiguous_with_edittext_uses_non_editable_click(self):
        typed_xml = self._douyin_typed_xml()
        res_xml = self._results_xml()
        dumps = iter([typed_xml, typed_xml, res_xml])
        adapter = A11yRuntimeAdapter(
            PermissionGuard(), target_package=PKG, execution_enabled=True, sleep_fn=lambda _: None,
        )
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(dumps)), \
             patch("a11y_bridge.click", return_value={"ok": True, "performed": True, "changed": True, "action_id": "dyclk001"}) as mock_click, \
             patch("a11y_bridge.ime_enter") as mock_enter, \
             patch("ui_tree.adb") as mock_adb:
            nodes = parse(adapter.dump_active_tree())
            prep = adapter.prepare_step(nodes)
            self.assertFalse(prep["stop"])
            sug = next(n for n in nodes if n.attr.get("resource-id") == f"{PKG}:id/ee7")
            out = adapter.execute_action({"action": "click", "id": 0}, [SimpleNamespace(node=sug)], PKG, 1080, 2400)
        self.assertTrue(out["ok"])
        self.assertEqual(out["kind"], "click")
        self.assertTrue(out["verified"])
        mock_click.assert_called_once()
        self.assertIs(mock_click.call_args.kwargs.get("non_editable"), True)
        mock_enter.assert_not_called()
        mock_adb.assert_not_called()

    def test_douyin_focused_edittext_click_with_passive_search_uses_ime_enter(self):
        typed_xml = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" resource-id="{PKG}:id/et_search_kw" '
            'text="端侧大模型" editable="true" clickable="true" focused="true" enabled="true" bounds="[121,132][782,242]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" resource-id="{PKG}:id/4p=" '
            'text="搜索" clickable="false" enabled="true" bounds="[882,121][1036,253]"/>'
        )
        res_xml = self._results_xml()
        dumps = iter([typed_xml, typed_xml, res_xml])
        adapter = A11yRuntimeAdapter(
            PermissionGuard(), target_package=PKG, execution_enabled=True, sleep_fn=lambda _: None,
        )
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(dumps)), \
             patch("a11y_bridge.ime_enter", return_value={"ok": True, "performed": True, "changed": True, "action_id": "dyent002"}) as mock_enter:
            nodes = parse(adapter.dump_active_tree())
            adapter.prepare_step(nodes)
            out = adapter.execute_action({"action": "click", "id": 0}, [SimpleNamespace(node=nodes[0])], PKG, 1080, 2400)
        self.assertTrue(out["ok"])
        self.assertEqual(out["kind"], "ime_enter")
        mock_enter.assert_called_once()

    def test_clickable_submit_button_disables_ime_enter_fallback(self):
        # When clickable "搜索" exists (like Xiaohongshu), duplicate non-editable suggestions stay ambiguous_target
        # and clicking the focused EditText must never fall back to ime_enter.
        xhs_xml = _xml(
            f'<node package="{XHS}" class="android.widget.EditText" text="端侧大模型" '
            'editable="true" clickable="true" focused="true" enabled="true" bounds="[166,132][776,253]"/>'
            f'<node package="{XHS}" class="android.widget.Button" text="搜索" '
            'clickable="true" enabled="true" bounds="[910,132][992,253]"/>'
            f'<node package="{XHS}" class="android.view.ViewGroup" clickable="true" enabled="true" bounds="[0,260][1080,380]">'
            f'<node package="{XHS}" class="android.widget.TextView" text="端侧大模型" clickable="false" enabled="true" bounds="[40,280][400,340]"/>'
            '</node>'
            f'<node package="{XHS}" class="android.view.ViewGroup" clickable="true" enabled="true" bounds="[0,380][1080,500]">'
            f'<node package="{XHS}" class="android.widget.TextView" text="端侧大模型" clickable="false" enabled="true" bounds="[40,400][400,460]"/>'
            '</node>'
        )
        dumps = iter([xhs_xml, xhs_xml])
        adapter = A11yRuntimeAdapter(
            PermissionGuard(), target_package=XHS, execution_enabled=True, sleep_fn=lambda _: None,
        )
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(dumps)), \
             patch("a11y_bridge.click") as mock_click, \
             patch("a11y_bridge.ime_enter") as mock_enter:
            nodes = parse(adapter.dump_active_tree())
            adapter.prepare_step(nodes)
            sug = next(n for n in nodes if n.attr.get("class") == "android.view.ViewGroup")
            out = adapter.execute_action({"action": "click", "id": 0}, [SimpleNamespace(node=sug)], XHS, 1080, 2400)
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "ambiguous_target")
        mock_click.assert_not_called()
        mock_enter.assert_not_called()

    def test_comment_field_never_triggers_ime_enter(self):
        comment_xml = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" resource-id="{PKG}:id/comment_input" '
            'hint="写评论" text="测试内容" editable="true" clickable="true" focused="true" enabled="true" bounds="[100,2100][800,2240]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" text="搜索" clickable="false" enabled="true" bounds="[882,121][1036,253]"/>'
        )
        dumps = iter([comment_xml, comment_xml])
        adapter = A11yRuntimeAdapter(
            PermissionGuard(), target_package=PKG, execution_enabled=True, sleep_fn=lambda _: None,
        )
        with patch("a11y_bridge.dump_xml", side_effect=lambda **kw: next(dumps)), \
             patch("a11y_bridge.ime_enter") as mock_enter, \
             patch("a11y_bridge.click") as mock_click:
            nodes = parse(adapter.dump_active_tree())
            adapter.prepare_step(nodes)
            # Comment field itself is blocked by classify_click ("写评论") -> never reaches ime_enter
            out = adapter.execute_action({"action": "click", "id": 0}, [SimpleNamespace(node=nodes[0])], PKG, 1080, 2400)
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "blocked_action")
        mock_enter.assert_not_called()
        mock_click.assert_not_called()


class TestLiveTreeCaptureAndPrefillGuard(unittest.TestCase):
    def test_live_cli_requires_ack_and_out(self):
        kit = Path(__file__).resolve().parents[1] / "tools" / "a11y_tree_kit.py"
        r1 = subprocess.run([sys.executable, str(kit), "--live"], capture_output=True, text=True)
        self.assertEqual(r1.returncode, 2)
        r2 = subprocess.run(
            [sys.executable, str(kit), "--live", "--operator-ack", "authorized-session"],
            capture_output=True, text=True,
        )
        self.assertEqual(r2.returncode, 2)

    def test_capture_live_session_sanitizes_before_write_and_replays(self):
        dirty_xml = _xml(
            f'<node package="{PKG}" class="android.widget.EditText" text="我的手机13800138000" '
            'editable="true" clickable="true" enabled="true" bounds="[100,100][800,220]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" text="secret_pin" '
            'password="true" clickable="false" enabled="true" bounds="[100,260][800,340]"/>'
            f'<node package="{PKG}" class="android.widget.TextView" text="端侧大模型" '
            'clickable="true" enabled="true" bounds="[100,400][800,500]"/>'
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "live.jsonl"
            summary = capture_live_session(
                out, episode_id="ep_live_01", scenario="douyin_search",
                goal="搜索端侧大模型", expected_pkg=PKG, count=2, interval_s=0.0,
                dump_fn=lambda: dirty_xml,
            )
            self.assertEqual(summary["captured"], 2)
            raw_text = out.read_text(encoding="utf-8")
            self.assertNotIn("13800138000", raw_text)
            self.assertNotIn("secret_pin", raw_text)
            self.assertEqual(pii_hits(raw_text), [])
            rows = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
            for row in rows:
                assert_record_clean(row)
            rep = replay(out)
            self.assertEqual(rep["count"], 2)

    def test_verify_adb_forwarded_phone_guards(self):
        # 1. Blocks if local llama-server.exe is running on Windows
        with self.assertRaises(SystemExit) as ctx:
            verify_adb_forwarded_phone(
                "http://127.0.0.1:18084", platform="win32",
                tasklist_fn=lambda: "llama-server.exe   1234 Console   1  100,000 K",
                adb_fn=lambda *a, **kw: b"9fb53d21 tcp:18084 tcp:18084\n",
            )
        self.assertIn("llama-server.exe", str(ctx.exception))

        # 2. Blocks if no ADB forward on that port
        with self.assertRaises(SystemExit) as ctx:
            verify_adb_forwarded_phone(
                "http://127.0.0.1:18084", platform="win32",
                tasklist_fn=lambda: "INFO: No tasks are running",
                adb_fn=lambda *a, **kw: b"",
            )
        self.assertIn("No ADB TCP forward", str(ctx.exception))

        # 3. Blocks if phone pidof llama-server is empty
        def _adb_no_pid(*args, **kw):
            return b"9fb53d21 tcp:18084 tcp:18084\n" if args[0] == "forward" else b""

        with self.assertRaises(SystemExit) as ctx:
            verify_adb_forwarded_phone(
                "http://127.0.0.1:18084", platform="win32",
                tasklist_fn=lambda: "INFO: No tasks are running",
                adb_fn=_adb_no_pid,
            )
        self.assertIn("pidof llama-server", str(ctx.exception))

        # 4. Passes when all three invariants hold
        def _adb_ok(*args, **kw):
            return b"9fb53d21 tcp:18084 tcp:18084\n" if args[0] == "forward" else b"24680\n"

        info = verify_adb_forwarded_phone(
            "http://127.0.0.1:18084", platform="win32",
            tasklist_fn=lambda: "INFO: No tasks are running",
            adb_fn=_adb_ok,
        )
        self.assertEqual(info, {"serial": "9fb53d21", "port": 18084, "phone_llama_pid": 24680})


if __name__ == "__main__":
    unittest.main()
