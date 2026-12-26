"""Offline unit tests for B04-Planner frontend, dataset builder, manifest gates, and Colab runner."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_b04_planner_data as b04_data  # noqa: E402
from scripts import exp_a11y_tree_planner as planner  # noqa: E402
from scripts import run_b04_planner  # noqa: E402
from ui_tree import Node  # noqa: E402


def _make_node(
    cls: str,
    bounds,
    *,
    text: str = "",
    desc: str = "",
    clickable: bool = False,
    editable: bool = False,
    scrollable: bool = False,
    pkg: str = "com.demo.app",
    parent=None,
) -> Node:
    n = Node(
        attr={
            "class": cls,
            "package": pkg,
            "text": text,
            "content-desc": desc,
            "enabled": "true",
            "clickable": "true" if clickable else "false",
            "editable": "true" if editable else "false",
            "scrollable": "true" if scrollable else "false",
        },
        bounds=bounds,
        parent=parent,
    )
    if parent is not None:
        parent.children.append(n)
    return n


class TestB04PlannerFrontend(unittest.TestCase):
    def test_fine_grained_gbnf_clk_edt_constraints(self):
        nodes = [
            _make_node("android.widget.TextView", (40, 120, 300, 200), text="设置"),
            _make_node("android.widget.EditText", (120, 220, 900, 320), text="搜索框", clickable=True, editable=True),
            _make_node("android.widget.Button", (920, 220, 1060, 320), text="确定", clickable=True),
        ]
        elems = planner.prune_ui_tree(nodes, 1080, 2400)
        self.assertEqual(len(elems), 3)
        gbnf = planner.build_action_grammar(elems)
        self.assertIn("root ::= click | type | swipe | back | done", gbnf)
        self.assertIn('clkid ::= "1" | "2"', gbnf)
        self.assertIn('edtid ::= "1"', gbnf)

        # Clicking non-clickable text node [0] or typing into non-editable button [2] must fail
        self.assertFalse(planner.parse_action('{"action":"click","id":0}', elems)["ok"])
        self.assertFalse(planner.parse_action('{"action":"type","id":2,"text":"hi"}', elems)["ok"])
        self.assertTrue(planner.parse_action('{"action":"click","id":2}', elems)["ok"])
        self.assertTrue(planner.parse_action('{"action":"type","id":1,"text":"端侧"}', elems)["ok"])

        # Screen without any editable field must physically omit `type` from grammar
        no_edt_elems = [e for e in elems if not e.editable]
        gbnf_no_edt = planner.build_action_grammar(no_edt_elems)
        self.assertIn("root ::= click | swipe | back | done", gbnf_no_edt)
        self.assertNotIn("edtid ::=", gbnf_no_edt)
        self.assertNotIn("type ::=", gbnf_no_edt)

        # Screen with only text nodes allows only swipe / back / done
        txt_only = [elems[0]]
        gbnf_txt = planner.build_action_grammar(txt_only)
        self.assertIn("root ::= swipe | back | done", gbnf_txt)

    def test_navigation_first_pruning_preserves_nav_and_edt_under_500_tokens(self):
        pkg = "com.demo.live"
        nodes = [
            _make_node("android.widget.ImageButton", (20, 110, 110, 200), desc="返回", clickable=True, pkg=pkg),
            _make_node("android.widget.Button", (930, 110, 1060, 200), desc="搜索", clickable=True, pkg=pkg),
            _make_node("android.widget.EditText", (130, 110, 880, 200), text="输入词", clickable=True, editable=True, pkg=pkg),
            _make_node("android.widget.TextView", (50, 2240, 200, 2360), text="首页", clickable=True, pkg=pkg),
        ]
        rv = _make_node("androidx.recyclerview.widget.RecyclerView", (0, 420, 1080, 2050), scrollable=True, pkg=pkg)
        nodes.append(rv)
        for i in range(36):
            y1 = 440 + i * 42
            nodes.append(
                _make_node(
                    "android.widget.TextView",
                    (40, y1, 900, y1 + 36),
                    text=f"滚动弹幕消息第{i:02d}条这是一段很长的动态列表文字",
                    clickable=True,
                    pkg=pkg,
                    parent=rv,
                )
            )
        for n in nodes:
            n._tree = nodes

        pruned = planner.prune_ui_tree(nodes, 1080, 2400, max_nodes=48)
        msgs, kept = planner.build_planner_messages(
            "搜索端侧模型并收藏", pkg, ["1:swipe_up->unchanged"], pruned, max_prompt_tokens=500
        )
        full = msgs[0]["content"] + "\n" + msgs[1]["content"]
        self.assertLessEqual(planner.estimate_tokens(full), 500)
        # Zero pixel coordinates in prompt
        self.assertNotIn("@(", msgs[1]["content"])
        self.assertNotIn("[20,110", msgs[1]["content"])
        # Contiguous re-indexed IDs 0..K-1
        self.assertEqual([e.idx for e in kept], list(range(len(kept))))
        # Stable top/bottom nav + editable input survive despite 36 scrolling barrage items
        labels = [e.label for e in kept]
        for must_have in ("返回", "搜索", "输入词", "首页"):
            self.assertTrue(any(must_have in lbl for lbl in labels), f"Missing {must_have} in {labels}")

    def test_history_state_diff_formatting(self):
        self.assertEqual(
            planner.format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置"),
            "1:click(2:设置)->changed",
        )
        self.assertEqual(
            planner.format_history_entry(2, {"action": "swipe_up"}, "unchanged"),
            "2:swipe_up->unchanged",
        )
        self.assertEqual(
            planner.format_history_entry(3, {"action": "click", "id": 5}, "error", target_label="设备设置", error="ambiguous_target"),
            "3:click(5:设备设置)->error(ambiguous_target)",
        )
        with self.assertRaises(ValueError):
            planner.format_history_entry(1, {"action": "back"}, "unknown_state")

    def test_generic_adb_gesture_fallback_on_bridge_errors(self):
        nodes = [
            _make_node("android.widget.Button", (920, 120, 1040, 220), text="搜索", clickable=True),
        ]
        elems = planner.prune_ui_tree(nodes, 1080, 2400)

        with mock.patch.object(planner.a11y_bridge, "click", return_value={"ok": False, "performed": False, "error": "stale_control"}), \
             mock.patch.object(planner, "adb", return_value=b"") as mock_adb:
            res = planner.execute_action({"action": "click", "id": 0}, elems, "com.demo.app", width=1080, height=2400)
            self.assertTrue(res["ok"])
            self.assertIn("fallback=adb_tap(980,170)", res["detail"])
            mock_adb.assert_called_once_with("shell", "input", "tap", "980", "170", timeout=8)

        with mock.patch.object(planner.a11y_bridge, "scroll", return_value={"ok": False, "performed": False, "error": "ambiguous_target"}), \
             mock.patch.object(planner, "adb", return_value=b"") as mock_adb:
            res = planner.execute_action({"action": "swipe_up"}, elems, "com.demo.app", width=1080, height=2400)
            self.assertTrue(res["ok"])
            self.assertIn("fallback=adb_swipe", res["detail"])
            mock_adb.assert_called_once_with("shell", "input", "swipe", "540", "1872", "540", "576", "320", timeout=10)

        with mock.patch.object(planner.a11y_bridge, "back", return_value={"ok": False, "performed": False, "error": "not_performed"}), \
             mock.patch.object(planner, "adb", return_value=b"") as mock_adb:
            res = planner.execute_action({"action": "back"}, elems, "com.demo.app", width=1080, height=2400)
            self.assertTrue(res["ok"])
            self.assertIn("fallback=adb_keyevent_4", res["detail"])
            mock_adb.assert_called_once_with("shell", "input", "keyevent", "4", timeout=8)


class TestB04DatasetAndColabRunner(unittest.TestCase):
    def test_android_control_forest_parser(self):
        sample_forest = """
windows {
  bounds_in_screen { right: 1080 bottom: 2400 }
  window_type: TYPE_APPLICATION
  is_active: true
  tree {
    nodes {
      bounds_in_screen { left: 0 top: 0 right: 1080 bottom: 2400 }
      class_name: "android.widget.FrameLayout"
      package_name: "com.example.demo"
      depth: 0
    }
    nodes {
      bounds_in_screen { left: 40 top: 120 right: 800 bottom: 220 }
      class_name: "android.widget.EditText"
      hint_text: "Search items"
      is_clickable: true
      is_editable: true
      is_focused: true
      depth: 1
    }
    nodes {
      bounds_in_screen { left: 820 top: 120 right: 1040 bottom: 220 }
      class_name: "android.widget.Button"
      text: "Go"
      is_clickable: true
      depth: 1
    }
  }
}
"""
        nodes, w, h, pkg = b04_data.parse_android_control_forest(sample_forest)
        self.assertEqual((w, h, pkg), (1080, 2400, "com.example.demo"))
        pruned = planner.prune_ui_tree(nodes, w, h)
        self.assertTrue(any(e.editable and "Search" in e.label for e in pruned))
        self.assertTrue(any(e.clickable and e.label == "Go" for e in pruned))

    def test_offline_zh_dataset_builder_zero_leakage_and_action_floors(self):
        tr, va = b04_data.build_datasets(
            train_parquet=None,
            val_parquet=None,
            train_size=120,
            val_size=30,
            zh_ratio=1.0,
            seed=20261226,
        )
        audit = b04_data.verify_gates(
            tr,
            va,
            locked_eval_paths=[ROOT / "eval" / "e0_benchmark.jsonl", ROOT / "eval" / "social_relevance_benchmark.jsonl"],
            min_train=100,
            max_train=200,
            expected_val=30,
        )
        self.assertTrue(audit["gates_passed"], audit["errors"])
        self.assertEqual(audit["leakage_hits"], 0)
        self.assertEqual(len(b04_data.pick_review_samples(tr)), 6)

    def test_committed_manifest_gates_and_format_alignment(self):
        mpath = ROOT / "data" / "b04_planner_manifest.json"
        self.assertTrue(mpath.is_file(), "data/b04_planner_manifest.json must exist")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        expected_sys_sha = hashlib.sha256(planner.PLANNER_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        self.assertEqual(manifest["system_prompt_sha256"], expected_sys_sha)

        audit = manifest["audit"]
        self.assertTrue(audit["gates_passed"], audit["errors"])
        self.assertEqual(audit["leakage_hits"], 0)
        self.assertEqual(audit["episode_overlap"], 0)
        self.assertEqual(audit["prompt_overlap"], 0)
        self.assertGreaterEqual(audit["train"]["n"], 3000)
        self.assertLessEqual(audit["train"]["n"], 5000)
        self.assertEqual(audit["val"]["n"], 300)

        for split_key in ("train", "val"):
            st = audit[split_key]
            self.assertGreaterEqual(st["lang_ratios"]["zh"], 0.20)
            self.assertGreaterEqual(st["action_ratios"]["back"], 0.08)
            self.assertGreaterEqual(st["action_ratios"]["done"], 0.08)
            self.assertGreaterEqual(st["action_ratios"]["type"], 0.08)
            self.assertGreaterEqual(st["action_ratios"]["swipe_up"], 0.10)
            self.assertLessEqual(st["token_max"], 500)

        self.assertEqual(len(manifest["review_samples"]), 6)

    def test_run_b04_planner_dry_run_clean_base_models(self):
        for size, expected_base, expected_gguf in (
            ("3b", "Qwen/Qwen2.5-3B-Instruct", "pocketgui-planner-3b-q4_0.gguf"),
            ("1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "pocketgui-planner-1.5b-q4_0.gguf"),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_b04_planner.main(["--model-size", size, "--dry-run"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["base_model"], expected_base)
            self.assertEqual(plan["expected_artifact"], expected_gguf)
            self.assertIn("--tuner_type lora", plan["sft_cmd"])
            self.assertNotIn("VL", plan["base_model"])
            self.assertNotIn("pocketgui-3b", plan["sft_cmd"])

        with self.assertRaises(ValueError):
            run_b04_planner.assert_clean_base_model("Qwen/Qwen2.5-VL-3B-Instruct")
        with self.assertRaises(ValueError):
            run_b04_planner.assert_clean_base_model("pocketgui-3b-q4_0.gguf")


if __name__ == "__main__":
    unittest.main()
