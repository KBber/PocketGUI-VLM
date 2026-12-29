"""Offline unit tests for B04-Planner frontend, dataset builder, manifest gates, and Colab runner."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import bench_b04_prefill_ablation as prefill_ablation  # noqa: E402
from eval import eval_b04_planner as b04_eval  # noqa: E402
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

    def test_unsafe_tap_fallback_blocked_and_type_decoupled_from_enter(self):
        nodes = [
            _make_node("android.widget.Button", (920, 120, 1040, 220), text="搜索", clickable=True),
            _make_node("android.widget.EditText", (120, 120, 880, 220), text="输入词", clickable=True, editable=True),
        ]
        elems = planner.prune_ui_tree(nodes, 1080, 2400)

        # stale_control & ambiguous_target MUST NEVER fall back to blind stale-coordinate adb tap
        for err_kind in ("stale_control", "ambiguous_target"):
            with mock.patch.object(planner.a11y_bridge, "click", return_value={"ok": False, "performed": False, "error": err_kind}), \
                 mock.patch.object(planner, "adb", return_value=b"") as mock_adb:
                res = planner.execute_action({"action": "click", "id": 1}, elems, "com.demo.app", width=1080, height=2400)
                self.assertFalse(res["ok"])
                self.assertEqual(res["error"], err_kind)
                self.assertIn("no_stale_tap", res["detail"])
                mock_adb.assert_not_called()

            with mock.patch.object(planner.a11y_bridge, "click", return_value={"ok": False, "performed": False, "error": err_kind}), \
                 mock.patch.object(planner, "adb", return_value=b"") as mock_adb:
                res = planner.execute_action({"action": "type", "id": 0, "text": "端侧"}, elems, "com.demo.app", width=1080, height=2400)
                self.assertFalse(res["ok"])
                self.assertEqual(res["error"], err_kind)
                mock_adb.assert_not_called()

        # Successful type MUST decouple input from submission (submit_enter=False, no KEYCODE_ENTER!)
        with mock.patch.object(planner.a11y_bridge, "click", return_value={"ok": True, "performed": True, "error": None}), \
             mock.patch.object(planner, "_input_text_generic", return_value=(True, "adb_keyboard_b64")) as mock_in, \
             mock.patch.object(planner.time, "sleep"):
            res = planner.execute_action({"action": "type", "id": 0, "text": "端侧模型"}, elems, "com.demo.app")
            self.assertTrue(res["ok"])
            mock_in.assert_called_once_with("端侧模型", submit_enter=False)

        # Safe global gestures (`swipe_up`, `back`) still retain generic ADB fallback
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

    def test_external_done_verifier_rejects_premature_done_and_continues_loop(self):
        xml_screen = (
            '<hierarchy rotation="0">'
            '<node index="0" text="视频" content-desc="" class="android.widget.Button" '
            'package="com.android.browser" clickable="true" enabled="true" bounds="[40,200][300,300]" />'
            '</hierarchy>'
        )
        calls = {"n": 0}

        def _fake_chat(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return ('{"action":"done","result":"视频"}', {"prompt_n": 100, "predicted_n": 8}, {})
            return ('{"action":"done","result":"已核实完成"}', {"prompt_n": 110, "predicted_n": 10}, {})

        def _strict_verifier(ctx):
            if ctx["step"] == 1:
                return False, "wrong_app:com.android.browser"
            return True, "verified_readback"

        with mock.patch.object(planner.a11y_bridge, "dump_xml", return_value=xml_screen), \
             mock.patch.object(planner, "chat", side_effect=_fake_chat), \
             mock.patch.object(planner.time, "sleep"):
            rep = planner.run_task_loop(
                "打开目标应用并收藏",
                base_url="http://127.0.0.1:18084",
                max_steps=3,
                done_verifier=_strict_verifier,
            )
        self.assertEqual(rep["status"], "done")
        self.assertEqual(rep["steps_taken"], 2)
        self.assertFalse(rep["steps"][0]["done_verified"])
        self.assertEqual(rep["steps"][0]["state_diff"], "error")
        self.assertIn("done_rejected:wrong_app", rep["steps"][0]["root_cause"])
        self.assertTrue(rep["steps"][1]["done_verified"])
        self.assertEqual(rep["final_result"], "已核实完成")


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
            train_size=160,
            val_size=40,
            zh_ratio=1.0,
            seed=20261226,
        )
        audit = b04_data.verify_gates(
            tr,
            va,
            locked_eval_paths=[ROOT / "eval" / "e0_benchmark.jsonl", ROOT / "eval" / "social_relevance_benchmark.jsonl"],
            min_train=140,
            max_train=200,
            expected_val=40,
        )
        self.assertTrue(audit["gates_passed"], audit["errors"])
        self.assertEqual(audit["leakage_hits"], 0)
        self.assertEqual(audit["raw_episode_overlap"], 0)
        self.assertEqual(audit["goal_exact_overlap"], 0)
        self.assertEqual(audit["goal_near_dup_overlap"], 0)
        self.assertEqual(audit["template_family_overlap"], 0)
        self.assertLessEqual(audit["layout_only_baseline"]["zh"]["exact_id_acc"], 0.40)
        self.assertEqual(len(b04_data.pick_review_samples(tr)), 6)

    def test_leakage_detector_catches_prefixed_raw_episode_and_near_dup_goals(self):
        tr, va = b04_data.build_datasets(
            train_parquet=None,
            val_parquet=None,
            train_size=120,
            val_size=30,
            zh_ratio=1.0,
            seed=20261226,
        )
        # Inject legacy split-prefixed overlapping raw_episode_id into val
        va_bad = list(va)
        leaked = json.loads(json.dumps(va_bad[0]))
        tr_ep = b04_data.canonical_raw_episode_id(tr[0]["meta"]["episode_id"])
        leaked["meta"]["episode_id"] = f"ac_val_{tr_ep}"
        leaked["meta"]["raw_episode_id"] = f"ac_val_{tr_ep}"
        va_bad[0] = leaked
        audit = b04_data.verify_gates(tr, va_bad, min_train=100, max_train=200, expected_val=30)
        self.assertFalse(audit["gates_passed"])
        self.assertGreaterEqual(audit["raw_episode_overlap"], 1)

    def test_cursor_real_desensitized_tree_interface_and_pii_guard(self):
        with tempfile.TemporaryDirectory() as td:
            good_path = Path(td) / "real_good.jsonl"
            sample = {
                "schema_version": b04_data.REAL_TREE_SCHEMA_VERSION,
                "sanitized": True,
                "episode_id": "cursor_ep_001",
                "template_family": "cursor_real_douyin",
                "split_hint": "val",
                "lang": "zh",
                "goal": "打开视频应用搜索端侧模型并收藏",
                "pkg": "com.example.video",
                "history": ["1:click(2:搜索)->changed"],
                "screen_size": [1080, 2400],
                "raw_xml": (
                    '<hierarchy rotation="0">'
                    '<node text="" content-desc="返回" class="android.widget.ImageButton" '
                    'package="com.example.video" clickable="true" enabled="true" bounds="[20,100][120,200]" />'
                    '<node text="搜索" content-desc="搜索" class="android.widget.Button" '
                    'package="com.example.video" clickable="true" enabled="true" bounds="[920,100][1040,200]" />'
                    '</hierarchy>'
                ),
                "target_action": {"action": "click"},
                "target_label": "搜索",
            }
            good_path.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
            tr_r, va_r = b04_data.load_real_desensitized_trees([good_path])
            self.assertEqual(len(tr_r), 0)
            self.assertEqual(len(va_r), 1)
            self.assertEqual(va_r[0]["meta"]["source"], "cursor_real_tree")
            self.assertEqual(json.loads(va_r[0]["messages"][2]["content"]), {"action": "click", "id": 1})

            # Unsanitized or PII-containing rows must raise ValueError
            bad_path = Path(td) / "real_pii.jsonl"
            bad_sample = dict(sample, goal="联系 13812345678 查看状态")
            bad_path.write_text(json.dumps(bad_sample, ensure_ascii=False) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                b04_data.load_real_desensitized_trees([bad_path])

    def test_committed_manifest_gates_and_format_alignment(self):
        mpath = ROOT / "data" / "b04_planner_manifest.json"
        self.assertTrue(mpath.is_file(), "data/b04_planner_manifest.json must exist")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        expected_sys_sha = hashlib.sha256(planner.PLANNER_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        self.assertEqual(manifest["system_prompt_sha256"], expected_sys_sha)

        audit = manifest["audit"]
        self.assertTrue(audit["gates_passed"], audit["errors"])
        self.assertEqual(audit["leakage_hits"], 0)
        self.assertEqual(audit["raw_episode_overlap"], 0)
        self.assertEqual(audit["goal_exact_overlap"], 0)
        self.assertEqual(audit["goal_near_dup_overlap"], 0)
        self.assertEqual(audit["template_family_overlap"], 0)
        self.assertEqual(audit["prompt_overlap"], 0)
        self.assertLessEqual(audit["layout_only_baseline"]["zh"]["exact_id_acc"], 0.40)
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
            for kind in b04_data.NO_PREMATURE_DONE_KINDS:
                self.assertGreaterEqual(st["no_premature_done_counts"][kind], 1)

        self.assertEqual(len(manifest["review_samples"]), 6)

    def test_run_b04_planner_dry_run_and_trainer_state_checkpoint_resolution(self):
        for size, expected_base, expected_gguf in (
            ("3b", "Qwen/Qwen2.5-3B-Instruct", "pocketgui-planner-v2-3b-q4_0.gguf"),
            ("1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "pocketgui-planner-v2-1.5b-q4_0.gguf"),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_b04_planner.main(["--model-size", size, "--dry-run"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["base_model"], expected_base)
            self.assertEqual(plan["expected_artifact"], expected_gguf)
            self.assertEqual(plan["epochs"], 2)
            self.assertEqual(plan["save_total_limit"], 6)
            self.assertEqual(plan["checkpoint_selection"], "trainer_state.json:best_model_checkpoint")
            self.assertIn("--tuner_type lora", plan["sft_cmd"])
            self.assertIn("--load_best_model_at_end true", plan["sft_cmd"])
            self.assertIn("--num_train_epochs 2", plan["sft_cmd"])
            self.assertNotIn("VL", plan["base_model"])
            self.assertNotIn("pocketgui-3b", plan["sft_cmd"])

        with self.assertRaises(ValueError):
            run_b04_planner.assert_clean_base_model("Qwen/Qwen2.5-VL-3B-Instruct")
        with self.assertRaises(ValueError):
            run_b04_planner.assert_clean_base_model("pocketgui-3b-q4_0.gguf")

        # Verify resolve_best_checkpoint picks trainer_state best_model_checkpoint (NOT newest mtime!)
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "v0-demo"
            ckpt_best = run_dir / "checkpoint-480"
            ckpt_last = run_dir / "checkpoint-720"
            for d in (ckpt_best, ckpt_last):
                d.mkdir(parents=True)
                (d / "adapter_config.json").write_text('{"r":16}', encoding="utf-8")
                (d / "adapter_model.safetensors").write_bytes(b"fake-adapter-bytes-" + d.name.encode("ascii"))
            state = {
                "global_step": 726,
                "best_global_step": 480,
                "best_metric": 0.08941,
                "best_model_checkpoint": str(ckpt_best),
            }
            (run_dir / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
            resolved = run_b04_planner.resolve_best_checkpoint(Path(td))
            self.assertEqual(resolved["selection_mode"], "trainer_state_best_model_checkpoint")
            self.assertEqual(resolved["checkpoint_name"], "checkpoint-480")
            self.assertEqual(resolved["checkpoint_step"], 480)
            self.assertAlmostEqual(resolved["best_metric_value"], 0.08941)

            # Missing trainer_state.json must raise unless explicit fallback requested
            (run_dir / "trainer_state.json").unlink()
            with self.assertRaises(RuntimeError):
                run_b04_planner.resolve_best_checkpoint(Path(td))
            fb = run_b04_planner.resolve_best_checkpoint(Path(td), allow_last_fallback=True)
            self.assertEqual(fb["selection_mode"], "fallback_max_step")
            self.assertEqual(fb["checkpoint_name"], "checkpoint-720")

    def test_eval_id_perturbation_and_offline_prefill_retention(self):
        tr, va = b04_data.build_datasets(
            train_parquet=None,
            val_parquet=None,
            train_size=120,
            val_size=30,
            zh_ratio=1.0,
            seed=20261226,
        )
        # Verify ID perturbation preserves target control label and remaps gold ID accurately
        click_row = next(r for r in va if r["meta"]["action_type"] == "click")
        orig_elems = b04_eval.parse_prompt_elements(click_row["messages"][1]["content"])
        orig_gold = json.loads(click_row["messages"][2]["content"])
        pert_row, ok = b04_eval.perturb_sample_ids(click_row, seed=42)
        self.assertTrue(ok)
        pert_elems = b04_eval.parse_prompt_elements(pert_row["messages"][1]["content"])
        pert_gold = json.loads(pert_row["messages"][2]["content"])
        self.assertEqual(
            orig_elems[orig_gold["id"]].label,
            pert_elems[pert_gold["id"]].label,
        )

        # Verify offline prefill budget retention across 500/350/250 (350 & 250 use compact prompt)
        ret = prefill_ablation.run_offline_budget_retention_study(va, budgets=(500, 350, 250))
        er = ret["eval_set_retention"]
        self.assertGreaterEqual(er["500"]["target_retention_rate"], er["250"]["target_retention_rate"])
        self.assertLessEqual(er["350"]["est_tokens_max"], 350)
        self.assertLessEqual(er["250"]["est_tokens_max"], 250)
        self.assertEqual(er["350"]["prompt_variant"], "compact")
        self.assertEqual(er["500"]["prompt_variant"], "full")

    def test_hardened_done_verifier_and_c09_adapter_interface(self):
        # 1. Wrong app (browser) rejected when goal does not ask for browser
        elem_video = planner.IndexedElement(
            idx=0, node=None, cls_short="Btn", label="收藏", primary_label="收藏",
            flags=("clk",), bounds=(40, 200, 200, 300), clickable=True, editable=False,
        )
        ok, reason = planner.default_done_verifier({
            "goal": "搜索端侧模型并收藏",
            "result": "已收藏端侧模型",
            "pkg": "com.android.browser",
            "elements": [elem_video],
            "raw_nodes": [],
        })
        self.assertFalse(ok)
        self.assertIn("wrong_app:com.android.browser", reason)

        # 2. Unverified favorite/save rejected even in right app
        ok, reason = planner.default_done_verifier({
            "goal": "搜索端侧模型并收藏",
            "result": "已收藏端侧模型",
            "pkg": "com.example.video",
            "elements": [elem_video],
            "raw_nodes": [],
        })
        self.assertFalse(ok)
        self.assertEqual(reason, "save_not_verified")

        # 3. Verified saved state + grounded evidence passes
        elem_saved = planner.IndexedElement(
            idx=0, node=None, cls_short="Btn", label="已收藏", primary_label="已收藏",
            flags=("clk", "sel"), bounds=(40, 200, 200, 300), clickable=True, editable=False,
        )
        elem_title = planner.IndexedElement(
            idx=1, node=None, cls_short="Text", label="端侧模型部署教程", primary_label="端侧模型部署教程",
            flags=("txt",), bounds=(40, 320, 600, 400), clickable=False, editable=False,
        )
        ok, reason = planner.default_done_verifier({
            "goal": "搜索端侧模型并收藏",
            "result": "已收藏端侧模型部署教程",
            "pkg": "com.example.video",
            "elements": [elem_saved, elem_title],
            "raw_nodes": [],
        })
        self.assertTrue(ok, reason)

        # 4. Placeholder or ungrounded result rejected
        ok, reason = planner.default_done_verifier({
            "goal": "查看蓝牙开关状态",
            "result": "done",
            "pkg": "com.android.settings",
            "elements": [elem_title],
            "raw_nodes": [],
        })
        self.assertFalse(ok)
        self.assertIn("missing_task_evidence", reason)

        # 5. Cursor C09 adapter protocol hook in run_task_loop
        class _MockC09Adapter:
            def __init__(self):
                self.dumped = 0
                self.executed = []
                self.verified = 0

            def dump_active_tree(self, *, retries: int = 3):
                self.dumped += 1
                return (
                    '<hierarchy rotation="0">'
                    '<node text="端侧模型" content-desc="已收藏" class="android.widget.Button" '
                    'package="com.example.video" clickable="true" selected="true" enabled="true" bounds="[40,200][300,300]" />'
                    '</hierarchy>'
                )

            def execute_action(self, action, elements, pkg, width, height):
                self.executed.append(action)
                return {"ok": True, "error": "", "detail": "c09_ok"}

            def verify_done(self, ctx):
                self.verified += 1
                return True, "c09_readback_ok"

        adapter = _MockC09Adapter()
        self.assertIsInstance(adapter, planner.C09ExecutionAdapter)
        seq = iter([
            ('{"action":"click","id":0}', {"prompt_n": 100, "predicted_n": 8}, {}),
            ('{"action":"done","result":"已收藏端侧模型"}', {"prompt_n": 110, "predicted_n": 10}, {}),
        ])
        with mock.patch.object(planner, "chat", side_effect=lambda **kw: next(seq)), \
             mock.patch.object(planner.time, "sleep"):
            rep = planner.run_task_loop(
                "搜索端侧模型并收藏",
                base_url="http://127.0.0.1:18084",
                max_steps=3,
                c09_adapter=adapter,
            )
        self.assertEqual(rep["status"], "done")
        self.assertEqual(rep["execution_backend"], "c09_adapter")
        self.assertEqual(len(adapter.executed), 1)
        self.assertEqual(adapter.verified, 1)
        self.assertGreaterEqual(adapter.dumped, 2)

    def test_eval_resume_rejects_config_drift_and_compare_markdown(self):
        _, va = b04_data.build_datasets(
            train_parquet=None,
            val_parquet=None,
            train_size=80,
            val_size=20,
            zh_ratio=1.0,
            seed=20261226,
        )
        subset = va[:2]
        with tempfile.TemporaryDirectory() as td:
            pred_path = Path(td) / "preds.jsonl"
            call_count = {"n": 0}

            def _fake_chat(**kwargs):
                call_count["n"] += 1
                return ('{"action":"back"}', {"prompt_n": 120, "predicted_n": 6, "prompt_ms": 50.0, "predicted_ms": 10.0}, {})

            with mock.patch.object(b04_eval, "chat", side_effect=_fake_chat):
                # First run evaluates 2 rows and writes per-step provenance
                out1, recs1 = b04_eval.evaluate_model_on_rows(
                    subset,
                    base_url="http://colab-remote:18084",
                    prompt_mode="v2",
                    checkpoint_jsonl=pred_path,
                    data_sha256="data_hash_1",
                    model_tag="v2",
                    model_sha256="model_hash_A",
                )
                self.assertEqual(call_count["n"], 2)
                self.assertEqual(len(recs1), 2)
                self.assertEqual(recs1[0]["model_sha256"], "model_hash_A")
                self.assertEqual(recs1[0]["data_sha256"], "data_hash_1")
                self.assertTrue(recs1[0]["sample_id"].startswith("clean_0001_"))
                self.assertIn("config_fingerprint", recs1[0])

                # Same config resumes cleanly with 0 extra LLM calls
                out2, recs2 = b04_eval.evaluate_model_on_rows(
                    subset,
                    base_url="http://colab-remote:18084",
                    prompt_mode="v2",
                    checkpoint_jsonl=pred_path,
                    data_sha256="data_hash_1",
                    model_tag="v2",
                    model_sha256="model_hash_A",
                )
                self.assertEqual(call_count["n"], 2)
                self.assertEqual(len(recs2), 2)
                self.assertEqual(out1["overall"]["action_accuracy"], out2["overall"]["action_accuracy"])

                # Changed model_sha256 MUST refuse to reuse old predictions!
                with self.assertRaises(ValueError):
                    b04_eval.evaluate_model_on_rows(
                        subset,
                        base_url="http://colab-remote:18084",
                        prompt_mode="v2",
                        checkpoint_jsonl=pred_path,
                        data_sha256="data_hash_1",
                        model_tag="v2",
                        model_sha256="model_hash_B",
                    )

                # Changed prompt_mode MUST also refuse to reuse old predictions!
                with self.assertRaises(ValueError):
                    b04_eval.evaluate_model_on_rows(
                        subset,
                        base_url="http://colab-remote:18084",
                        prompt_mode="v1",
                        checkpoint_jsonl=pred_path,
                        data_sha256="data_hash_1",
                        model_tag="v2",
                        model_sha256="model_hash_A",
                    )

        # Verify strict v1 vs v2 comparison Markdown builder
        def _mock_rep(action_acc: float, target_acc: float, exact_acc: float, false_done: float, pert_acc: float, data_sha: str = "sha_same"):
            return {
                "eval_data_sha256": data_sha,
                "eval_n": 300,
                "perturb_n": 120,
                "use_grammar": True,
                "model_tag": "mock",
                "model": {
                    "overall": {
                        "n": 300,
                        "action_accuracy": action_acc,
                        "target_accuracy": target_acc,
                        "exact_action_match": exact_acc,
                        "false_done_rate": false_done,
                        "recovery_accuracy": 0.85,
                    },
                    "en": {"n": 210, "action_accuracy": action_acc, "exact_action_match": exact_acc},
                    "zh": {"n": 90, "action_accuracy": action_acc, "exact_action_match": exact_acc},
                    "no_premature_done_slices": {
                        "empty_tree": {"n": 10, "exact_action_match": 0.9, "false_done_rate": 0.0},
                        "wrong_app": {"n": 10, "exact_action_match": 0.8, "false_done_rate": 0.0},
                        "search_incomplete": {"n": 10, "exact_action_match": 0.8, "false_done_rate": 0.0},
                        "not_saved": {"n": 10, "exact_action_match": 0.8, "false_done_rate": 0.0},
                        "consecutive_failures": {"n": 20, "exact_action_match": 0.85, "false_done_rate": 0.0},
                    },
                },
                "id_perturbation": {
                    "n": 120,
                    "original_exact_match": exact_acc,
                    "perturbed_exact_match": pert_acc,
                    "delta_exact_match": round(pert_acc - exact_acc, 4),
                    "target_accuracy_drop": round(exact_acc - pert_acc, 4),
                },
            }

        rep_v1 = _mock_rep(0.60, 0.53, 0.47, 0.12, 0.45)
        rep_v2 = _mock_rep(0.84, 0.78, 0.74, 0.02, 0.72)
        md = b04_eval.build_v1_vs_v2_compare_markdown(rep_v1, rep_v2)
        self.assertIn("Action Accuracy", md)
        self.assertIn("PASS: Action Accuracy >= 80%", md)
        self.assertIn("PASS: False Done Rate <= 3%", md)
        self.assertIn("not_saved", md)
        self.assertIn("consecutive_failures", md)

        # Mismatched data SHA must raise ValueError
        with self.assertRaises(ValueError):
            b04_eval.build_v1_vs_v2_compare_markdown(rep_v1, _mock_rep(0.84, 0.78, 0.74, 0.02, 0.72, data_sha="sha_diff"))


if __name__ == "__main__":
    unittest.main()
