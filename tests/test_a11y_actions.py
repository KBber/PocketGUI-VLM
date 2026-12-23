"""Offline checks for identity-checked a11y click / scroll / back."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_bridge
from tests.test_a11y_bridge import BridgeCase, PKG, XML


class TestActionClient(BridgeCase):
    def test_click_sends_identity_and_reuses_action_id_on_retry(self):
        fake = self.phone({
            "click": [
                None,
                ({"ok": True, "performed": True, "changed": True, "duplicate": True,
                  "action_id": "retry001"}, b""),
            ]
        })
        row = a11y_bridge.click(PKG, "收藏", (900, 1600, 1080, 1760), action_id="retry001")
        self.assertTrue(row["ok"])
        self.assertTrue(row["duplicate"])
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(fake.requests[0], fake.requests[1])
        self.assertIn("action_id=retry001", fake.requests[0])
        self.assertIn("label=", fake.requests[0])
        self.assertNotIn("input", fake.requests[0])

    def test_click_timeout_does_not_fall_back_to_adb(self):
        self.phone({})
        with patch("ui_tree.adb") as adb:
            row = a11y_bridge.click(PKG, "收藏", "[900,1600][1080,1760]", action_id="timeout1", retries=1)
        self.assertFalse(row["ok"])
        self.assertFalse(row["performed"])
        adb.assert_not_called()

    def test_unconfirmed_click_is_not_repeated_by_the_client(self):
        fake = self.phone({
            "click": [({"ok": True, "performed": True, "changed": False, "status": "unconfirmed",
                        "action_id": "once0001"}, b"")],
        })
        row = a11y_bridge.click(PKG, "收藏", (900, 1600, 1080, 1760), action_id="once0001")
        self.assertTrue(row["ok"])
        self.assertEqual(row["status"], "unconfirmed")
        self.assertEqual(fake.requests.count(fake.requests[0]), 1)

    def test_scroll_and_back_encode_direction_and_package(self):
        fake = self.phone({
            "scroll": [({"ok": True, "performed": True, "changed": True, "action_id": "scroll01"}, b"")],
            "back": [({"ok": True, "performed": True, "changed": True, "action_id": "back0001"}, b"")],
        })
        scroll = a11y_bridge.scroll(PKG, "forward", action_id="scroll01")
        back = a11y_bridge.back(package=PKG, action_id="back0001")
        self.assertTrue(scroll["ok"] and back["ok"])
        self.assertTrue(fake.requests[0].startswith("scroll "))
        self.assertIn("dir=forward", fake.requests[0])
        self.assertTrue(fake.requests[1].startswith("back "))
        self.assertIn("pkg=" + PKG, fake.requests[1])

    def test_ambiguous_server_error_is_returned_without_retrying_a_new_click(self):
        fake = self.phone({
            "click": [({"ok": False, "performed": False, "error": "ambiguous_target",
                        "action_id": "ambig001"}, b"")],
        })
        row = a11y_bridge.click(PKG, "时钟", (50, 300, 250, 500), action_id="ambig001")
        self.assertFalse(row["ok"])
        self.assertEqual(row["error"], "ambiguous_target")
        self.assertEqual(len(fake.requests), 1)


@unittest.skipUnless(shutil.which("javac") and shutil.which("java"), "needs a JDK")
class TestActionIdentityHost(unittest.TestCase):
    def test_hybrid_identity_rules(self):
        android = ROOT / "android" / "a11y_bridge"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["javac", "-encoding", "UTF-8", "-d", tmp,
                 str(android / "src" / "dev" / "pocketgui" / "bridge" / "ActionIdentity.java"),
                 str(android / "hosttest" / "dev" / "pocketgui" / "bridge" / "ActionIdentityHostTest.java")],
                check=True, capture_output=True,
            )
            out = subprocess.run(
                ["java", "-cp", tmp, "dev.pocketgui.bridge.ActionIdentityHostTest"],
                check=True, capture_output=True, text=True,
            )
        self.assertIn("ok", out.stdout)


if __name__ == "__main__":
    unittest.main()
