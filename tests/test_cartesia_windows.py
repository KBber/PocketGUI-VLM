"""Windows setup with in-memory credentials and no audio, phone or network."""
import io
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import cartesia_voice
from tools import cartesia_windows as launcher


class Missing(Exception):
    winerror = 1168


class WindowsSetupTests(TestCase):
    def setUp(self):
        self.store = Mock(CRED_TYPE_GENERIC=1, CRED_PERSIST_LOCAL_MACHINE=2)
        self.store.CredRead.side_effect = Missing

        def save(entry):
            self.assertIsInstance(entry["CredentialBlob"], str)
            self.store.CredRead.side_effect = None
            self.store.CredRead.return_value = dict(entry, CredentialBlob=entry["CredentialBlob"].encode("utf-16-le"))

        self.store.CredWrite.side_effect = save
        modules = {"win32cred": self.store, "pywintypes": SimpleNamespace(error=Missing)}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.dict(cartesia_voice.os.environ, {}, clear=True))
        self.enterContext(patch.object(sys, "platform", "win32"))

    def test_round_trip_and_override(self):
        self.assertEqual(cartesia_voice.credentials(), ("", ""))
        launcher.save_credentials("mock-only", "")
        self.assertEqual(cartesia_voice.credentials(), ("mock-only", ""))
        voice = "00000000-0000-0000-0000-000000000001"
        launcher.save_credentials("mock-only", voice)
        self.assertEqual(cartesia_voice.credentials(), ("mock-only", voice))
        entry = self.store.CredWrite.call_args.args[0]
        self.assertEqual(entry["TargetName"], "PocketGUI/Cartesia")
        self.assertEqual(entry["Persist"], 2)
        self.assertNotIn("mock-only", entry["UserName"])
        self.store.CredRead.reset_mock()
        with patch.dict(cartesia_voice.os.environ, {"CARTESIA_API_KEY": "override"}):
            self.assertEqual(cartesia_voice.credentials(), ("override", ""))
        self.store.CredRead.assert_not_called()

    def test_bad_values_do_not_overwrite(self):
        for key, voice in [("", ""), ("a\nb", ""), ('"quoted"', ""), ("mock-only", "not-a-uuid")]:
            with self.assertRaises(ValueError):
                launcher.save_credentials(key, voice)
        self.store.CredWrite.assert_not_called()

    def test_setup_is_offline_and_start_is_parse_only(self):
        main = Mock(return_value=0)
        with patch.dict(sys.modules, {"hybrid_agent": SimpleNamespace(main=main)}), \
                patch.object(sys, "path", sys.path.copy()), patch.object(sys, "argv", ["--live-a11y"]), \
                patch.object(sys, "stdout", io.StringIO()), patch.object(launcher, "setup") as setup:
            setup.return_value = None
            launcher.main()
            main.assert_not_called()
            for speak in (True, False):
                setup.return_value = speak
                launcher.main()
                self.assertEqual(sys.argv[1:], ["--mic", "--asr-provider", "cartesia"]
                                 + (["--speak"] if speak else []))
