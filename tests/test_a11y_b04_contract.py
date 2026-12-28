"""Pure-data contract: C09 mock trees must satisfy Antigravity d35a1a3 B04 ingestion."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui_tree import parse

FIXTURE = ROOT / "tests" / "fixtures" / "c09_mock_trees.jsonl"
FAILED_C09 = ("nav_settings", "system_search", "xhs_detail", "bili_grid", "popup")


def _label_of(node) -> str:
    return (
        (node.attr.get("text") or "").strip()
        or (node.attr.get("content-desc") or "").strip()
        or (node.attr.get("hint") or "").strip()
    )


def resolve_b04_target(row: dict):
    """Mirror d35a1a3 load_real_desensitized_trees field reading and ID resolution."""
    target_act = dict(row.get("target_action") or {})
    act_name = target_act.get("action")
    if act_name in ("swipe_up", "back", "done"):
        return target_act, None
    if act_name not in ("click", "type"):
        return None, None
    if isinstance(target_act.get("id"), int):
        return target_act, None
    nodes = parse(row.get("raw_xml") or "")
    target_label = str(row.get("target_label", "")).strip()
    target_bounds = row.get("target_bounds")
    hit = None
    if target_bounds and len(target_bounds) == 4:
        wanted = tuple(int(v) for v in target_bounds)
        for node in nodes:
            if node.bounds != wanted:
                continue
            if act_name == "click" and not node.flag("clickable"):
                continue
            if act_name == "type" and not (
                node.flag("editable") or "EditText" in node.attr.get("class", "")
            ):
                continue
            hit = node
            break
    if hit is None and target_label:
        for node in nodes:
            label = _label_of(node)
            if target_label not in label and target_label not in node.labels() and target_label != label:
                continue
            if act_name == "click" and not node.flag("clickable"):
                continue
            if act_name == "type" and not (
                node.flag("editable") or "EditText" in node.attr.get("class", "")
            ):
                continue
            hit = node
            break
    if hit is None:
        return None, None
    resolved = dict(target_act)
    resolved["target_label"] = _label_of(hit)
    resolved["target_bounds"] = list(hit.bounds)
    return resolved, hit


class TestB04CrossBranchContract(unittest.TestCase):
    def test_fixture_imports_eleven_of_eleven_with_correct_targets(self):
        rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 11)
        resolved = []
        for row in rows:
            self.assertEqual(row["schema_version"], "b04_real_tree_v1")
            self.assertIs(row["sanitized"], True)
            stored = row.get("target_action") or {}
            extra = [key for key in stored if key not in ("action", "id", "text")]
            self.assertEqual(extra, [], msg=row.get("scenario"))
            action, hit = resolve_b04_target(row)
            self.assertIsNotNone(action, msg=row.get("scenario"))
            resolved.append((row, action, hit))
        self.assertEqual(len(resolved), 11)
        by_name = {row["scenario"]: (row, action, hit) for row, action, hit in resolved}
        for name in FAILED_C09:
            self.assertIn(name, by_name)
            row, action, hit = by_name[name]
            self.assertTrue(row.get("target_label") or row.get("target_bounds"), msg=name)
            self.assertIsNotNone(hit, msg=name)
        search = by_name["system_search"]
        self.assertEqual(search[1]["action"], "type")
        self.assertTrue(search[2].flag("editable") or "EditText" in search[2].attr.get("class", ""))
        self.assertEqual(search[0]["target_bounds"], [80, 120, 1000, 220])
        nav = by_name["nav_settings"]
        self.assertEqual(nav[1]["action"], "click")
        self.assertEqual(_label_of(nav[2]), "设置")
        self.assertEqual(by_name["empty_tree"][1]["action"], "back")
        self.assertTrue(by_name["empty_tree"][0].get("allow_empty_tree"))


if __name__ == "__main__":
    unittest.main()
