"""Offline unit tests for Direction 2: B03 zero-leakage dataset builder, phone server launcher, and Colab runner."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_b03_text_data as b03_data
from scripts import run_b03
from scripts import start_phone_server as phone_srv


class TestB03DatasetBuilder(unittest.TestCase):
    def test_zero_leakage_determinism_and_dialect_balance(self):
        locked = [ROOT / "eval" / "e0_benchmark.jsonl", ROOT / "eval" / "e0_smoke.jsonl"]
        train_a, val_a = b03_data.generate_rows(seed=20261224, locked_eval_paths=locked)
        train_b, val_b = b03_data.generate_rows(seed=20261224, locked_eval_paths=locked)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertGreaterEqual(len(train_a), 400)
        self.assertGreaterEqual(len(val_a), 80)

        t_stats = b03_data.verify_no_leakage(train_a, locked)
        v_stats = b03_data.verify_no_leakage(val_a, locked)
        self.assertTrue(0.40 <= t_stats["neg_ratio"] <= 0.80, t_stats)
        self.assertTrue(0.40 <= v_stats["neg_ratio"] <= 0.80, v_stats)

        t_norms = {b03_data.norm_text(r["messages"][0]["content"]) for r in train_a}
        v_norms = {b03_data.norm_text(r["messages"][0]["content"]) for r in val_a}
        self.assertFalse(t_norms & v_norms)

        # Verify all 5 dialect tags exist and every assistant message is strict valid JSON
        seen_dialects = set()
        for row in train_a + val_a:
            dialect = row["meta"]["dialect"]
            seen_dialects.add(dialect)
            ans = json.loads(row["messages"][1]["content"])
            if dialect == "social_save":
                self.assertEqual(set(ans.keys()), {"save"})
                self.assertIsInstance(ans["save"], bool)
            else:
                self.assertEqual(set(ans.keys()), {"id"})
                self.assertIs(type(ans["id"]), int)
        self.assertEqual(
            seen_dialects,
            {"e0_intent", "e0_candidate", "e0_topic", "social_save", "router_select"},
        )

    def test_leakage_detector_catches_injected_benchmark_query_and_snippet(self):
        bench = ROOT / "eval" / "e0_benchmark.jsonl"
        cases = [json.loads(ln) for ln in bench.read_text(encoding="utf-8").splitlines() if ln.strip()]
        intent_case = next(c for c in cases if c["task"] == "intent")
        topic_case = next(c for c in cases if c["task"] == "topic")

        leaked_query_row = {
            "messages": [
                {"role": "user", "content": b03_data.format_e0_prompt("intent", intent_case["query"], intent_case["choices"])},
                {"role": "assistant", "content": '{"id": -1}'},
            ],
            "meta": {"dialect": "e0_intent", "label_type": "neg"},
        }
        with self.assertRaises(AssertionError):
            b03_data.verify_no_leakage([leaked_query_row], [bench])

        leaked_snip_row = {
            "messages": [
                {"role": "user", "content": b03_data.format_social_prompt("任意新主题", topic_case["choices"])},
                {"role": "assistant", "content": '{"save": false}'},
            ],
            "meta": {"dialect": "social_save", "label_type": "neg"},
        }
        with self.assertRaises(AssertionError):
            b03_data.verify_no_leakage([leaked_snip_row], [bench])


class TestPhoneServerAndRunB03(unittest.TestCase):
    def test_phone_server_script_cpu_opencl_and_pure_text_modes(self):
        # 1. CPU vision baseline
        cpu_sh = phone_srv.build_server_script(
            remote_dir="/data/local/tmp/pocketgui",
            bin_dir=phone_srv.resolve_bin_dir("/data/local/tmp/pocketgui", "cpu", "auto"),
            backend="cpu",
            model="pocketgui-3b-q4_k_m.gguf",
            mmproj="mmproj-f16.gguf",
        )
        self.assertIn("/data/local/tmp/pocketgui/bin_cpu/llama-server", cpu_sh)
        self.assertIn("--mmproj mmproj-f16.gguf", cpu_sh)
        self.assertIn("-ngl 0 --no-mmproj-offload", cpu_sh)
        self.assertIn("-np 1", cpu_sh)

        # 2. Adreno 740 OpenCL Q4_0 vision
        ocl_sh = phone_srv.build_server_script(
            remote_dir="/data/local/tmp/pocketgui",
            bin_dir=phone_srv.resolve_bin_dir("/data/local/tmp/pocketgui", "opencl", "auto"),
            backend="opencl",
            model="pocketgui-3b-q4_0.gguf",
            mmproj="mmproj-q8_0.gguf",
            n_gpu_layers=99,
        )
        self.assertIn("export LD_LIBRARY_PATH=/data/local/tmp/pocketgui/bin_opencl:/vendor/lib64:/system/vendor/lib64", ocl_sh)
        self.assertIn("-m pocketgui-3b-q4_0.gguf --mmproj mmproj-q8_0.gguf -ngl 99", ocl_sh)
        self.assertNotIn("--no-mmproj-offload", ocl_sh)

        # 3. Pure-text 1.5B router (--no-mmproj)
        txt_sh = phone_srv.build_server_script(
            remote_dir="/data/local/tmp/pocketgui",
            bin_dir=phone_srv.resolve_bin_dir("/data/local/tmp/pocketgui", "cpu", "auto"),
            backend="cpu",
            model="pocketgui-router-1.5b-q4_k_m.gguf",
            no_mmproj=True,
        )
        self.assertIn("-m pocketgui-router-1.5b-q4_k_m.gguf -ngl 0 -t 4 -c 2048 -np 1", txt_sh)
        self.assertNotIn("--mmproj", txt_sh)
        self.assertNotIn("--image-max-tokens", txt_sh)

        # CLI --print-script runs purely offline without ADB
        with redirect_stdout(io.StringIO()) as out:
            rc = phone_srv.main(["--backend", "opencl", "--model", "pocketgui-router-1.5b-q4_0.gguf", "--no-mmproj", "--print-script"])
            self.assertEqual(rc, 0)
            self.assertIn("bin_opencl/llama-server -m pocketgui-router-1.5b-q4_0.gguf -ngl 99", out.getvalue())

    def test_run_b03_dry_run_and_candidates_manifest(self):
        with redirect_stdout(io.StringIO()) as out:
            orig = sys.argv
            try:
                sys.argv = ["run_b03.py", "--stage", "all", "--dry-run"]
                rc = run_b03.main()
            finally:
                sys.argv = orig
            self.assertEqual(rc, 0)
            plan = json.loads(out.getvalue())
            self.assertEqual(plan["use_hf"], "1")
            self.assertEqual(plan["hf_transfer"], "1")
            self.assertIn("Qwen/Qwen2.5-1.5B-Instruct", plan["sample_text_sft_cmd"])
            self.assertIn("pocketgui-router-1.5b-q4_k_m.gguf", plan["expected_artifacts"])
            self.assertIn("pocketgui-3b-q4_0.gguf", plan["expected_artifacts"])

        cands = json.loads((ROOT / "scripts" / "b03_candidates.json").read_text(encoding="utf-8"))
        ids = {c["id"] for c in cands["candidates"]}
        self.assertIn("pocketgui-router-1.5b-q4_k_m-cpu", ids)
        self.assertIn("pocketgui-router-1.5b-q4_0-opencl", ids)
        self.assertIn("pocketgui-3b-q4_0-opencl", ids)


if __name__ == "__main__":
    unittest.main()
