"""Offline checks for the C02 probe helpers and the C05 page catalog."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.bench_c02_probe import SCENES, _summarise  # noqa: E402
from eval.bench_ui_backend import _suite_summary  # noqa: E402


class TestC02Summarise(unittest.TestCase):
    def test_failures_and_percentiles(self):
        rows = [
            {"ping": {"ok": True, "wall_ms": 10, "handle_ms": 1, "queue_ms": 0, "lane": "ping", "error": None}},
            {"ping": {"ok": True, "wall_ms": 20, "handle_ms": 2, "queue_ms": 0, "lane": "ping", "error": None}},
            {"ping": {"ok": False, "wall_ms": 2000, "handle_ms": None, "queue_ms": None, "lane": None, "error": "timed out"}},
        ]
        summary = _summarise(rows, "ping")
        self.assertEqual(summary["attempts"], 3)
        self.assertEqual(summary["ok"], 2)
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["errors"], {"timed out": 1})
        self.assertEqual(summary["lanes"], ["ping"])
        self.assertEqual(summary["wall_ms_p50"], 10.0)

    def test_required_scenes_are_present(self):
        self.assertEqual(set(SCENES), {"home", "settings", "douyin", "xhs"})

    def test_failed_ping_is_counted_without_requiring_dump_samples(self):
        rows = [
            {"ping": {"ok": False, "wall_ms": 2000, "handle_ms": None, "queue_ms": None, "lane": None, "error": "timed out"}},
        ]
        summary = _summarise(rows, "ping")
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["ok"], 0)


class TestC05Catalog(unittest.TestCase):
    def test_catalog_has_thirty_pages(self):
        pages = json.loads((ROOT / "eval" / "c05_pages.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pages), 30)
        ids = [p["id"] for p in pages]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(pages[0]["kind"], "home")

    def test_suite_gate(self):
        pages = [{
            "runs": 10,
            "a11y": {"ok": 10, "p90_ms": 120.0},
            "uiautomator": {"ok": 10},
            "recall_actionable_mean": 1.0,
        } for _ in range(30)]
        summary = _suite_summary(pages)
        self.assertTrue(summary["meets_c05"])
        pages[0]["a11y"]["p90_ms"] = 800.0
        self.assertFalse(_suite_summary(pages)["meets_c05"])


if __name__ == "__main__":
    unittest.main()
