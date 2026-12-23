"""Tests for the accessibility bridge client, backend selection, and the Java XML writer.

The phone side is replaced by a local TCP server speaking the bridge protocol, which is what the
client sees through `adb forward`. Nothing here touches a device.
"""

import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_bridge
import ui_tree

PKG = "com.example.app"
XML = (
    "<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation=\"0\">"
    f'<node index="0" text="" class="android.widget.FrameLayout" package="{PKG}" enabled="true" '
    'clickable="false" bounds="[0,0][1080,2400]">'
    f'<node index="0" text="收藏" class="android.widget.Button" package="{PKG}" enabled="true" '
    'clickable="true" bounds="[900,1600][1080,1760]"></node>'
    "</node></hierarchy>"
)


class FakePhone:
    """Plays the service end of the protocol. `script` maps a command to a list of replies, used in order."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.requests = []
        phone = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                line = self.rfile.readline().decode("utf-8").strip()
                phone.requests.append(line)
                replies = phone.script.get(line.split(" ")[0], [])
                reply = replies.pop(0) if len(replies) > 1 else (replies[0] if replies else None)
                if reply is None:
                    return  # close without answering, as adb does when nothing listens on the phone
                if isinstance(reply, bytes):
                    self.wfile.write(reply)
                    return
                meta, body = reply
                meta = dict({"v": 1, "ok": True, "len": len(body)}, **meta)
                self.wfile.write(json.dumps(meta).encode("utf-8") + b"\n" + body)

        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class BridgeCase(unittest.TestCase):
    def phone(self, script):
        fake = FakePhone(script)
        self.addCleanup(fake.close)
        forward = patch("a11y_bridge._forward_port", return_value=fake.port)
        forward.start()
        self.addCleanup(forward.stop)
        sleep = patch("a11y_bridge.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        thaw = patch("a11y_bridge.thaw")
        thaw.start()
        self.addCleanup(thaw.stop)
        keep = patch("a11y_bridge.start_keep_loop")
        keep.start()
        self.addCleanup(keep.stop)
        return fake


class TestDump(BridgeCase):
    def test_dump_returns_xml_the_existing_parser_understands(self):
        self.phone({"dump": [({"nodes": 2, "truncated": False, "pkg": PKG}, XML.encode("utf-8"))]})
        xml = a11y_bridge.dump_xml()
        nodes = ui_tree.parse(xml)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(ui_tree.foreground_package(nodes), PKG)
        self.assertEqual(nodes[1].labels(), ["收藏"])
        self.assertEqual(a11y_bridge.last_meta["nodes"], 2)

    def test_dump_asks_for_a_fresh_tree_of_the_active_window_by_default(self):
        fake = self.phone({"dump": [({}, XML.encode("utf-8"))]})
        a11y_bridge.dump_xml()
        self.assertEqual(fake.requests, ["dump windows=active fresh=1"])

    def test_truncated_tree_is_not_returned(self):
        # A partial tree could be missing the very overlay or button the caller is checking for.
        fake = self.phone({"dump": [({"truncated": True}, XML.encode("utf-8"))]})
        self.assertIsNone(a11y_bridge.dump_xml(retries=2))
        self.assertEqual(len(fake.requests), 2)

    def test_missing_root_is_retried(self):
        fake = self.phone({"dump": [({"ok": False, "error": "no_root"}, b""), ({}, XML.encode("utf-8"))]})
        self.assertIsNotNone(a11y_bridge.dump_xml(retries=3))
        self.assertEqual(len(fake.requests), 2)

    def test_service_not_listening_gives_none_rather_than_raising(self):
        self.phone({})
        self.assertIsNone(a11y_bridge.dump_xml(retries=1))
        self.assertIsNone(a11y_bridge.ping())
        self.assertEqual(a11y_bridge.last_meta["error"], "not_listening")

    def test_body_shorter_than_announced_is_rejected(self):
        self.phone({"dump": [b'{"v": 1, "ok": true, "len": 9999}\n<hierarchy']})
        self.assertIsNone(a11y_bridge.dump_xml(retries=1))
        self.assertEqual(a11y_bridge.last_meta["error"], "short_body")

    def test_ping_rejects_other_protocol_versions(self):
        self.phone({"ping": [({"v": 2}, b"")]})
        self.assertIsNone(a11y_bridge.ping())

    def test_probe_keeps_ping_and_dump_timings_apart(self):
        self.phone({
            "ping": [({"handle_ms": 1, "queue_ms": 0, "lane": "ping", "pid": 42, "seq": 7}, b"")],
            "dump": [({"handle_ms": 18, "queue_ms": 2, "lane": "work", "nodes": 2, "ms": 16.5, "pkg": PKG},
                      XML.encode("utf-8"))],
        })
        row = a11y_bridge.probe_once()
        self.assertTrue(row["ping"]["ok"])
        self.assertTrue(row["dump"]["ok"])
        a11y_bridge.thaw.assert_called()
        self.assertEqual(row["ping"]["lane"], "ping")
        self.assertEqual(row["dump"]["lane"], "work")
        self.assertEqual(row["ping"]["handle_ms"], 1)
        self.assertEqual(row["dump"]["nodes"], 2)
        self.assertGreaterEqual(row["ping"]["wall_ms"], 0)
        self.assertGreaterEqual(row["dump"]["wall_ms"], 0)

    def test_timed_call_records_timeout_without_raising(self):
        self.phone({})
        row = a11y_bridge.timed_call("ping", timeout=0.2)
        self.assertFalse(row["ok"])
        self.assertEqual(row["error"], "not_listening")
        self.assertIsNone(row["handle_ms"])

    def test_probe_skips_dump_after_ping_failure(self):
        fake = self.phone({})
        row = a11y_bridge.probe_once()
        self.assertFalse(row["ping"]["ok"])
        self.assertFalse(row["dump"]["ok"])
        self.assertEqual(row["dump"]["error"], "skipped_after_ping_failure")
        self.assertEqual(fake.requests, ["ping", "ping"])


class TestBackendSelection(BridgeCase):
    def test_default_backend_is_uiautomator(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("POCKETGUI_UI_BACKEND", None)
            self.assertEqual(ui_tree.ui_backend(), "uiautomator")

    def test_a11y_backend_does_not_fall_back_to_uiautomator(self):
        # Running `uiautomator dump` would disconnect the service, so a failed dump must stay a failure.
        # (The port forward, the only adb call this backend makes, is stubbed out by self.phone.)
        self.phone({"dump": [({}, XML.encode("utf-8")), ({"ok": False, "error": "no_root"}, b"")]})
        with patch.dict(os.environ, {"POCKETGUI_UI_BACKEND": "a11y"}), patch("ui_tree.adb") as adb:
            self.assertIn("<hierarchy", ui_tree.dump_xml(retries=1))
            self.assertIsNone(ui_tree.dump_xml(retries=2))
            adb.assert_not_called()

    def test_unknown_backend_is_an_error_not_a_silent_default(self):
        with patch.dict(os.environ, {"POCKETGUI_UI_BACKEND": "a11y "}):
            self.assertEqual(ui_tree.ui_backend(), "a11y")
        with patch.dict(os.environ, {"POCKETGUI_UI_BACKEND": "accessibility"}):
            with self.assertRaises(RuntimeError):
                ui_tree.dump_xml()


class FakeSettings:
    """Stands in for `adb shell settings|appops` and records what was written."""

    def __init__(self, services):
        self.values = {"enabled_accessibility_services": services, "accessibility_enabled": "1" if services else "0"}

    def __call__(self, *args, timeout=30):
        if args[:2] == ("shell", "settings"):
            verb, key = args[2], args[4]
            if verb == "get":
                return (self.values.get(key) or "null").encode() + b"\n"
            if verb == "put":
                self.values[key] = args[5]
            elif verb == "delete":
                self.values.pop(key, None)
        return b""


class TestEnableDisable(unittest.TestCase):
    OTHER = "com.google.android.marvin.talkback/.TalkBackService"

    def run_with(self, services, fn):
        settings = FakeSettings(services)
        with patch("ui_tree.adb", side_effect=settings), patch("a11y_bridge.ping", return_value={"ok": True}), \
                patch("a11y_bridge.start_keep_loop"), patch("a11y_bridge.thaw"):
            result = fn()
        return settings.values, result

    def test_enable_appends_to_existing_services(self):
        values, ok = self.run_with(self.OTHER, a11y_bridge.enable)
        self.assertTrue(ok)
        self.assertEqual(values["enabled_accessibility_services"], self.OTHER + ":" + a11y_bridge.SERVICE)
        self.assertEqual(values["accessibility_enabled"], "1")

    def test_enable_from_nothing(self):
        values, _ = self.run_with("", a11y_bridge.enable)
        self.assertEqual(values["enabled_accessibility_services"], a11y_bridge.SERVICE)

    def test_enable_is_idempotent_for_either_spelling_of_the_component(self):
        long_form = "dev.pocketgui.bridge/dev.pocketgui.bridge.TreeService"
        values, _ = self.run_with(long_form, a11y_bridge.enable)
        self.assertEqual(values["enabled_accessibility_services"], long_form)

    def test_disable_removes_only_the_bridge(self):
        values, _ = self.run_with(self.OTHER + ":" + a11y_bridge.SERVICE, a11y_bridge.disable)
        self.assertEqual(values["enabled_accessibility_services"], self.OTHER)
        self.assertEqual(values["accessibility_enabled"], "1")

    def test_disable_last_service_clears_the_setting(self):
        values, _ = self.run_with(a11y_bridge.SERVICE, a11y_bridge.disable)
        self.assertNotIn("enabled_accessibility_services", values)
        self.assertEqual(values["accessibility_enabled"], "0")

    def test_enable_reports_failure_when_service_never_answers(self):
        settings = FakeSettings("")
        with patch("ui_tree.adb", side_effect=settings), patch("a11y_bridge.ping", return_value=None), \
                patch("a11y_bridge.time.sleep"), patch("a11y_bridge.start_keep_loop"), \
                patch("a11y_bridge.thaw"):
            self.assertFalse(a11y_bridge.enable(wait_s=0.05))


class TestCompareTrees(unittest.TestCase):
    def test_identical_trees_have_full_recall(self):
        result = a11y_bridge.compare_trees(XML, XML)
        self.assertEqual(result["all"]["recall"], 1.0)
        self.assertEqual(result["actionable"], dict(result["actionable"], reference=1, matched=1, recall=1.0))

    def test_missing_button_shows_up_in_actionable_recall(self):
        without_button = XML.replace('clickable="true"', 'clickable="false"')
        result = a11y_bridge.compare_trees(XML, without_button)
        self.assertEqual(result["all"]["recall"], 0.5)
        self.assertEqual(result["actionable"]["recall"], 0.0)
        self.assertEqual(result["actionable"]["missing"][0]["text"], "收藏")

    def test_duplicates_are_counted_not_collapsed(self):
        row = f'<node text="x" package="{PKG}" enabled="true" clickable="true" bounds="[0,0][10,10]"/>'
        result = a11y_bridge.compare_trees(f"<hierarchy>{row}{row}</hierarchy>", f"<hierarchy>{row}</hierarchy>")
        self.assertEqual(result["all"]["matched"], 1)
        self.assertEqual(result["all"]["recall"], 0.5)


@unittest.skipUnless(shutil.which("javac") and shutil.which("java"), "needs a JDK")
class TestJavaXmlWriter(unittest.TestCase):
    """Runs the phone's XML writer on the desktop JVM and feeds its output to the Python parser."""

    CASES = [
        ("plain", "收藏 128", "收藏 128"),
        ("markup", 'a<b>&"c\'', 'a<b>&"c\''),
        ("line breaks survive attribute normalisation", "第一行\n第二行\r\t末", "第一行\n第二行\r\t末"),
        ("emoji pair kept", "好看\U0001F384", "好看\U0001F384"),
        ("lone high surrogate", "a\ud83cb", "a.b"),
        ("lone low surrogate", "a\udf84b", "a.b"),
        ("control characters", "a\x00\x01\x1fb\x7f", "a...b."),
        ("non-characters", "a\ufffe\uffff\ufdd0b", "a...b"),
        ("empty", "", ""),
    ]

    def test_output_parses_and_round_trips(self):
        android = ROOT / "android" / "a11y_bridge"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["javac", "-encoding", "UTF-8", "-d", tmp,
                 str(android / "src" / "dev" / "pocketgui" / "bridge" / "XmlOut.java"),
                 str(android / "hosttest" / "dev" / "pocketgui" / "bridge" / "XmlOutHostTest.java")],
                check=True, capture_output=True,
            )
            stdin = "".join(
                text.encode("utf-16-be", "surrogatepass").hex() + "\n" for _, text, _ in self.CASES
            )
            out = subprocess.run(
                ["java", "-cp", tmp, "dev.pocketgui.bridge.XmlOutHostTest"],
                input=stdin.encode("ascii"), check=True, capture_output=True,
            ).stdout.decode("utf-8")

        root = ET.fromstring(out[out.index("<hierarchy"):])
        got = [n.get("text") for n in root.iter("node")]
        for (name, _, want), text in zip(self.CASES, got):
            with self.subTest(name):
                self.assertEqual(text, want)
        self.assertEqual(len(got), len(self.CASES))
        # The project parser needs bounds to keep a node, so check the document with the real one too.
        with_bounds = out.replace("<node ", '<node bounds="[0,0][1,1]" ')
        self.assertEqual(len(ui_tree.parse(with_bounds)), len(self.CASES))


if __name__ == "__main__":
    unittest.main()
