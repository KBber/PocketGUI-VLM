"""Round 8: trainer input gate, provenance, checkpoint selection and export. No GPU, no ms-swift."""
import contextlib
import hashlib
import io
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import build_b04_planner_data as bd
from eval import eval_b04_planner as ev
from scripts import exp_a11y_tree_planner as pf
from scripts import run_b04_planner as tp

BASE = "Qwen/Qwen2.5-3B-Instruct"
V3 = {"prompt_mode": "compact", "history_vocab": "v3", "max_prompt_tokens": 400}


def row(answer='{"action":"click","id":0}', goal="打开设置", mode="compact", vocab="v3", pkg="com.demo.app",
        history="无", controls=("设置",), **meta):
    lines = "\n".join(f"[{i}] {label}|Btn|clk" for i, label in enumerate(controls))
    return {"messages": [
        {"role": "system", "content": pf.resolve_system_prompt(mode)},
        {"role": "user", "content": f"目标:{goal}\n包:{pkg}\n历史:{history}\n控件:\n{lines}\n动作:"},
        {"role": "assistant", "content": answer},
    ], "meta": {"prompt_mode": mode, "history_vocab": vocab, **meta}}


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name) / "my drive"  # a space, on purpose
        self.tmp.mkdir()
        self.train, self.val = self.tmp / "b04_planner_train.jsonl", self.tmp / "b04_planner_val.jsonl"

    def data(self, train=None, val=None):
        for path, rows in ((self.train, train or [row()]), (self.val, val or [row(goal="启动日历")])):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def manifest(self, name="b04_planner_manifest.json", gates=True, files=None, **changes):
        sha = {f"{k}_sha256": hashlib.sha256(p.read_bytes()).hexdigest()
               for k, p in (("train", self.train), ("val", self.val))}
        body = {**V3, "files": {**sha, **(files or {})}, "audit": {"gates_passed": gates}, "real_train_repeat": 2,
                "system_prompt_sha256": hashlib.sha256(pf.PLANNER_SYSTEM_PROMPT_COMPACT.encode()).hexdigest(), **changes}
        path = self.tmp / name
        path.write_text(json.dumps(body), encoding="utf-8")
        return path

    def check(self, **kw):
        return tp.validate_training_inputs(self.train, self.val, **{**V3, **kw})

    def refused(self, pattern, **kw):
        with self.assertRaisesRegex(tp.TrainingInputError, pattern) as caught:
            self.check(**kw)
        self.assertFalse(caught.exception.report["ok"])
        return str(caught.exception)

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tp.main(["--train-data", str(self.train), "--val-data", str(self.val),
                            "--work-root", str(self.tmp / "work"), "--drive-root", str(self.tmp / "drive"),
                            "--llama-dir", str(self.tmp / "llama"), *map(str, argv)])
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code


class InputGateTest(TempCase):
    def test_good_data_passes(self):
        self.data()
        report = self.check()
        self.assertTrue(report["ok"])
        self.assertIn("no manifest", report["warnings"][0])
        path = self.manifest()
        report = self.check()
        self.assertEqual((str(path), hashlib.sha256(path.read_bytes()).hexdigest(), 2),
                         tuple(report["manifest"][k] for k in ("path", "sha256", "real_train_repeat")))
        self.assertEqual([], report["warnings"])

    def test_stale_v2_data(self):
        self.data(train=[row(), row(mode="v2", vocab="v2")])
        message = self.refused("system prompt is 'v2', not 'compact'")
        self.assertIn("history vocab is 'v2', not 'v3'", message)
        self.assertIn("first at line 2", message)
        self.data(val=[row(goal="启动日历", mode="v2")])
        self.refused("val: 1 row.*system prompt")

    def test_v3_data_is_refused_for_v2(self):
        self.data()
        self.refused("system prompt is 'compact', not 'v2'", prompt_mode="v2", history_vocab="v2", max_prompt_tokens=500)

    def test_token_budget_is_recomputed(self):
        self.data(train=[row(controls=[f"按钮{i}" for i in range(40)], est_tokens=10)])
        self.refused("over 400 estimated tokens")

    def test_rows_ms_swift_would_drop(self):
        self.data()
        self.refused("--max-length 60 is too small", max_length=60)

    def test_home_back(self):
        self.data(train=[row('{"action":"back"}', pkg="com.oem.launcher")])
        self.refused("home screen")
        self.assertTrue(self.check(forbid_home_back=False)["ok"])
        self.data(train=[row('{"action":"back"}', pkg="com.oem.launcher", mode="v2", vocab="v2")],
                  val=[row(goal="启动日历", mode="v2", vocab="v2")])
        self.assertTrue(self.check(prompt_mode="v2", history_vocab="v2")["ok"])

    def test_bad_rows(self):
        extra = row()
        extra["messages"][1]["loss"] = True  # would train on the prompt
        cases = {
            "valid action": row('{"action":"click","id":7}'), "valid action ": row("click 0"),
            "shortened": row(history="1:done->error(done_rejected:em…)"), "system/user/assistant": extra,
            "system/user/assistant ": {"messages": []},
        }
        for pattern, bad in cases.items():
            with self.subTest(pattern):
                self.data(train=[bad])
                self.refused(pattern.strip())
        self.data(train=[row()], val=[row()])
        self.refused("both train and val")
        self.train.write_text("", encoding="utf-8")
        self.refused("train: no rows")

    def test_errors_do_not_quote_rows(self):
        self.data(train=[row(goal="私密目标内容", answer="nope")])
        self.assertNotIn("私密目标内容", self.refused("valid action"))

    def test_manifest_mismatches(self):
        self.data()
        for pattern, change in {
            "train_sha256": {"files": {"train_sha256": "0" * 64}}, "val_sha256": {"files": {"val_sha256": "0" * 64}},
            "prompt_mode": {"prompt_mode": "v2"}, "history_vocab": {"history_vocab": "v2"},
            "max_prompt_tokens": {"max_prompt_tokens": 350}, "system_prompt_sha256": {"system_prompt_sha256": "x"},
            "gates_passed": {"gates": False}, "gates_passed ": {"audit": {}},
        }.items():
            with self.subTest(pattern):
                self.manifest(**change)
                self.refused(pattern.strip())
        self.manifest().write_text("[]", encoding="utf-8")
        self.refused("not a readable manifest")

    def test_history_steps_must_match(self):
        self.data([row(history_steps=4)], [row(goal="启动日历", history_steps=4)])
        self.manifest(history_steps=4)
        self.refused("history keeps 4 steps, not 5")
        self.assertTrue(self.check(history_steps=4)["ok"])
        self.data()  # rows without the field were built with 5
        self.manifest()
        self.assertTrue(self.check()["ok"])
        self.refused("history keeps 5 steps, not 4", history_steps=4)

    def test_manifest_lookup(self):
        self.data()
        short = self.manifest("planner_manifest.json", gates=False)
        self.refused("gates_passed")
        good = self.manifest()
        with self.assertRaisesRegex(ValueError, "Two manifests"):
            self.check()
        self.assertTrue(self.check(manifest=good)["ok"])
        self.refused("gates_passed", manifest=short)
        with self.assertRaises(FileNotFoundError):
            self.check(manifest=self.tmp / "missing.json")

    def test_only_clean_bases(self):
        self.data()
        for base in ("Qwen/Qwen2.5-VL-3B-Instruct", "vision-sft-3b", "/content/pocketgui-planner-v2-3b", "Qwen/Qwen2.5-3B"):
            with self.subTest(base), self.assertRaisesRegex(ValueError, "non-clean"):
                self.check(base_model=base)
        for spec in tp.MODEL_SPECS.values():
            tp.assert_clean_base_model(spec["base_model"])

    def test_builder_output_passes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            bd.main(["--prompt-mode", "compact", "--history-vocab", "v3", "--max-prompt-tokens", "400",
                     "--train-size", "600", "--val-size", "100", "--train-out", str(self.train), "--val-out", str(self.val),
                     "--manifest-out", str(self.tmp / "b04_planner_manifest.json"),
                     "--train-parquet", str(self.tmp / "none"), "--val-parquet", str(self.tmp / "none")])
        self.assertEqual(0, self.cli("--version-tag", "v3.1", "--validate-only"))
        self.assertEqual(1, self.cli("--version-tag", "v3", "--validate-only"))
        self.assertIn("history keeps 3 steps, not 5", self.stdout)
        self.assertEqual(1, self.cli("--validate-only"))
        self.assertIn("not 'v2'", self.stdout)


class PlanTest(TempCase):
    def plan(self, *argv):
        self.assertEqual(0, self.cli("--dry-run", *argv))
        return json.loads(self.stdout)

    def flags(self, plan):
        words = [w for w in shlex.split(plan["sft_cmd"]) if "=" not in w][2:]
        return dict(zip(words[::2], words[1::2]))

    def test_defaults_are_still_v2(self):
        plan = self.plan()
        self.assertEqual(("v2", "v2", 500, 2, 6), tuple(plan[k] for k in (
            "prompt_mode", "history_vocab", "max_prompt_tokens", "epochs", "save_total_limit")))
        self.assertEqual("pocketgui-planner-v2-3b-q4_0.gguf", plan["expected_artifact"])
        flags = self.flags(plan)
        for key, value in {"learning_rate": "1e-4", "max_length": "640", "eval_steps": "100", "save_steps": "100",
                           "lora_rank": "16", "lora_alpha": "32", "lora_dropout": "0.05", "weight_decay": "0.1",
                           "lr_scheduler_type": "cosine", "seed": "42", "data_seed": "42", "loss_scale": "default",
                           "save_total_limit": "6"}.items():
            self.assertEqual(value, flags["--" + key], key)

    def test_v3_plan(self):
        self.data(train=[row(goal=f"打开第{i}项") for i in range(330)])
        path = self.manifest()
        plan = self.plan("--version-tag", "v3", "--epochs", 3, "--eval-steps", 5, "--save-steps", 5,
                         "--lora-dropout", "0.1", "--weight-decay", "0.01", "--seed", 7, "--lr-scheduler-type", "linear")
        self.assertEqual(V3, {k: plan[k] for k in V3})
        self.assertEqual(hashlib.sha256(pf.PLANNER_SYSTEM_PROMPT_COMPACT.encode()).hexdigest(), plan["system_prompt_sha256"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), plan["manifest_sha256"])
        self.assertTrue(plan["input_check"]["ok"])
        # ceil(ceil(330/4)/4) = 21 steps an epoch, 63 in all, saved every 5 and at the end.
        self.assertEqual((63, 13, 13), (plan["training_config"]["total_steps"], plan["expected_checkpoints"],
                                        plan["save_total_limit"]))
        self.assertIn("final step 63", " ".join(plan["warnings"]))
        flags = self.flags(plan)
        self.assertEqual(("0.1", "0.01", "7", "linear", "13", str(self.train)), tuple(flags["--" + k] for k in (
            "lora_dropout", "weight_decay", "seed", "lr_scheduler_type", "save_total_limit", "dataset")))

    def test_every_v3_tag_selects_the_v3_contract(self):
        for tag, budget in {"v3": 400, "v3.0": 400, "v3.1": 400, "V3.1": 400, "v3.1-rc1": 400, "v3.2": 400, "v3.1_350": 350,
                            "v3_350": 350, "v3-400": 400, "v3.1_400": 400, "v3-big": 400}.items():
            with self.subTest(tag):
                plan = self.plan("--version-tag", tag)
                self.assertEqual(("compact", "v3", budget, True), (
                    plan["prompt_mode"], plan["history_vocab"], plan["max_prompt_tokens"],
                    plan["training_config"]["forbid_home_back"]))
                # v3 itself was trained with 5 history steps; everything after it uses 3.
                self.assertEqual(3 if tag.lower().startswith("v3.") and tag != "v3.0" else 5, plan["history_steps"])
        self.assertEqual(400, self.plan("--version-tag", "v3.1", "--max-prompt-tokens", 400)["max_prompt_tokens"])
        self.assertEqual(350, self.plan("--version-tag", "v3", "--max-prompt-tokens", 350)["max_prompt_tokens"])
        self.assertEqual("v2", self.plan("--version-tag", "v30")["prompt_mode"])

    def test_dry_run_reports_bad_data(self):
        self.data()
        plan = self.plan()
        self.assertFalse(plan["input_check"]["ok"])
        self.assertIn("system prompt", plan["input_check"]["errors"][0])

    def test_explicit_limit_is_kept_with_a_warning(self):
        self.data(train=[row(goal=f"打开第{i}项") for i in range(160)])
        plan = self.plan("--version-tag", "v3", "--save-steps", 2, "--eval-steps", 2, "--save-total-limit", 3)
        self.assertEqual(3, plan["save_total_limit"])
        self.assertIn("--save-total-limit 3", " ".join(plan["warnings"]))

    def test_settings_that_would_fail_late(self):
        for argv, pattern in ((("--save-steps", 75, "--eval-steps", 50), "multiple"), (("--save-total-limit", 0), "at least 1"),
                              (("--version-tag", "../x"), "version-tag"), (("--gguf-name", "a/b.gguf"), "gguf-name")):
            with self.subTest(argv), self.assertRaisesRegex(ValueError, pattern):
                self.cli("--dry-run", *argv)

    def test_paths_with_spaces_survive_the_shell(self):
        plan = self.plan()
        self.assertIn(str(self.tmp / "llama" / "build" / "bin" / "llama-quantize"), shlex.split(plan["quant_cmd"]))
        self.assertIn(str(self.tmp / "work" / "b04_v2_3b" / "merged_hf"), shlex.split(plan["merge_cmd"]))


def make_run(run, losses, best=None, base=BASE, best_dir=None, keep=None):
    """What ms-swift leaves behind: {step: eval_loss} with a trainer_state in every checkpoint."""
    best = best or min(losses, key=losses.get)
    log = []
    for step, loss in losses.items():
        log.append({"step": step, "eval_loss": loss})
        if keep and step not in keep:
            continue
        ckpt = run / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
        (ckpt / "adapter_model.safetensors").write_text(f"{run.name}-{step}")
        (ckpt / "trainer_state.json").write_text(json.dumps({
            "global_step": step, "best_model_checkpoint": str((best_dir or run) / f"checkpoint-{best}"),
            "best_metric": losses[best], "best_global_step": best, "log_history": log}))
    return run


class CheckpointTest(TempCase):
    def resolve(self, **kw):
        info = tp.resolve_best_checkpoint(self.tmp, **kw)
        return info["checkpoint_dir"].relative_to(self.tmp).as_posix(), info

    def test_best_and_runners_up(self):
        make_run(self.tmp / "v0-20270101-000000", {50: .5, 100: .2, 150: .3})
        path, info = self.resolve()
        self.assertEqual("v0-20270101-000000/checkpoint-100", path)
        self.assertEqual([100, 150, 50], [c["step"] for c in info["candidates"]])
        self.assertEqual(.2, info["best_metric_value"])

    def test_pruned_checkpoints_are_not_offered(self):
        make_run(self.tmp / "v0-x", {50: .5, 100: .2, 150: .3}, keep=(100, 150))
        self.assertEqual([100, 150], [c["step"] for c in self.resolve()[1]["candidates"]])

    def test_an_older_longer_run_is_not_selected(self):
        make_run(self.tmp / "v2-20270101-000000", {100: .1, 500: .2})
        make_run(self.tmp / "v10-20270102-000000", {100: .4, 200: .3})
        self.assertEqual("v10-20270102-000000/checkpoint-200", self.resolve()[0])
        self.assertEqual("v2-20270101-000000/checkpoint-100", self.resolve(ignore_runs={"v10-20270102-000000"})[0])

    def test_new_run_without_checkpoints_does_not_fall_back_to_the_old_one(self):
        make_run(self.tmp / "v0-x", {100: .1})
        for fallback, error in ((False, RuntimeError), (True, FileNotFoundError)):
            with self.assertRaises(error):
                self.resolve(ignore_runs={"v0-x"}, allow_last_fallback=fallback)

    def test_moved_run(self):
        make_run(self.tmp / "v0-x", {50: .1, 100: .3}, best_dir=Path("/gone/v0-x"))
        self.assertEqual("v0-x/checkpoint-50", self.resolve()[0])

    def test_missing_best_is_an_error(self):
        make_run(self.tmp / "v0-x", {50: .1, 100: .3}, keep=(100,))
        with self.assertRaisesRegex(FileNotFoundError, "pruned"):
            self.resolve()

    def test_damaged_files(self):
        run = make_run(self.tmp / "v0-x", {50: .1, 100: .05})
        (run / "checkpoint-100" / "adapter_model.safetensors").write_text("")
        with self.assertRaisesRegex(FileNotFoundError, "adapter weights"):
            self.resolve()
        (run / "checkpoint-100" / "trainer_state.json").write_text("{")
        with self.assertRaisesRegex(RuntimeError, "Unreadable"):
            self.resolve()

    def test_adapter_base(self):
        for i, (base, ok) in enumerate({
            BASE: True, "/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/abc": True,
            "/root/.cache/modelscope/Qwen/Qwen2___5-3B-Instruct": True, "Qwen/Qwen2.5-VL-3B-Instruct": False,
            "Qwen/Qwen2.5-1.5B-Instruct": False, "Qwen/Qwen2.5-3B-Instruct-AWQ": False,
        }.items()):
            ckpt = make_run(self.tmp / f"v{i}-x", {1: .1}, base=base) / "checkpoint-1"
            with self.subTest(base):
                if ok:
                    self.assertEqual(base, tp.check_adapter_base(ckpt, BASE))
                else:
                    with self.assertRaisesRegex(ValueError, "was trained on"):
                        tp.check_adapter_base(ckpt, BASE)


class FullRunTest(TempCase):
    """`main()` with the shell commands replaced by what they would write."""

    def setUp(self):
        super().setUp()
        self.data()
        self.manifest()
        (self.tmp / "drive").mkdir()
        self.commands, self.crash = [], False
        self.work = self.tmp / "work" / "b04_v3_3b"
        for name, value in {"run_stream": self.shell, "detect_gpu_profile": lambda: ("L4", 22.5, "bfloat16"),
                            "ensure_llama_cpp": lambda d: (d / "convert.py", d / "llama-quantize"),
                            "sys": mock.Mock(wraps=tp.sys, platform="linux", stderr=io.StringIO())}.items():
            patcher = mock.patch.object(tp, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def shell(self, command, **_):
        words = shlex.split(command)
        self.commands.append(words)
        if "sft" in words:
            out = Path(words[words.index("--output_dir") + 1])
            make_run(out / f"v{len(list(out.glob('v*')))}-t", {50: .4, 100: .2, 150: .3})
            if self.crash:
                raise RuntimeError("out of memory")
        elif "export" in words:
            Path(words[words.index("--output_dir") + 1]).mkdir(parents=True)
        elif "--outfile" in words:
            Path(words[-1]).write_text("f16")
        else:
            Path(words[-2]).write_text("gguf " + str(len(self.commands)))

    def meta(self, name="b04_planner_v3_meta.json"):
        return json.loads((self.work / "artifacts" / name).read_text(encoding="utf-8"))

    def test_meta_has_the_whole_contract(self):
        self.assertEqual(0, self.cli("--version-tag", "v3", "--seed", 7))
        meta = self.meta()
        self.assertEqual({**V3, "seed": 7}, {k: meta[k] for k in (*V3, "seed")})
        self.assertEqual(hashlib.sha256(pf.PLANNER_SYSTEM_PROMPT_COMPACT.encode()).hexdigest(), meta["system_prompt_sha256"])
        manifest = self.tmp / "b04_planner_manifest.json"
        self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), meta["manifest_sha256"])
        self.assertEqual(hashlib.sha256(self.train.read_bytes()).hexdigest(), meta["train_sha256"])
        self.assertEqual(("cosine", 0.05, 0.1), tuple(meta[k] for k in ("lr_scheduler_type", "lora_dropout", "weight_decay")))
        self.assertEqual(("checkpoint-100", "this_run"), (meta["checkpoint"], meta["training_config_source"]))
        self.assertEqual([100, 150, 50], [c["step"] for c in meta["checkpoint_candidates"]])
        self.assertEqual(meta, json.loads(next((self.tmp / "drive").rglob("b04_planner_v3_meta.json")).read_text()))

    def test_bad_data_stops_before_the_gpu(self):
        self.data(train=[row(mode="v2")])
        with mock.patch.object(tp, "detect_gpu_profile", side_effect=AssertionError("GPU used")):
            with self.assertRaises(tp.TrainingInputError):
                self.cli("--version-tag", "v3")
        self.assertEqual([], self.commands)

    def test_v3_data_cannot_be_saved_under_the_v2_name(self):
        with self.assertRaisesRegex(ValueError, "--version-tag v3"):
            self.cli("--prompt-mode", "compact", "--history-vocab", "v3", "--max-prompt-tokens", 400)
        self.assertEqual([], self.commands)

    def test_comparing_checkpoints_keeps_every_artifact(self):
        self.cli("--version-tag", "v3", "--epochs", 3)
        runner_up = self.work / "lora_out" / "v0-t" / "checkpoint-150"
        # The flags given now differ, but the checkpoint's own settings are recorded.
        self.cli("--version-tag", "v3", "--export-checkpoint", runner_up, "--gguf-name", "v3-150.gguf")
        meta = self.meta("v3-150_meta.json")
        self.assertEqual((3, "recorded_at_training", 150), (
            meta["epochs"], meta["training_config_source"], meta["weight_provenance"]["selected_checkpoint_step"]))
        for folder in (self.work / "artifacts", self.tmp / "drive" / "b04_planner_v3_artifacts" / "3b"):
            sums = dict(reversed(ln.split("  ")) for ln in (folder / "SHA256SUMS.txt").read_text().splitlines())
            self.assertEqual({"pocketgui-planner-v3-3b-q4_0.gguf", "v3-150.gguf"}, set(sums))
            for name, digest in sums.items():
                self.assertEqual(digest, tp.sha256_file(folder / name))

    def test_export_with_other_data_is_refused(self):
        self.cli("--version-tag", "v3")
        self.data(train=[row(goal="打开相机")])
        self.manifest()
        with self.assertRaisesRegex(ValueError, "different train_sha256"):
            self.cli("--version-tag", "v3", "--export-checkpoint", self.work / "lora_out" / "v0-t" / "checkpoint-50")

    def test_checkpoints_of_a_crashed_run_keep_their_settings(self):
        self.crash = True
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.cli("--version-tag", "v3", "--seed", 9)
        self.assertEqual(0, self.cli("--version-tag", "v3", "--export-checkpoint",
                                     self.work / "lora_out" / "v0-t" / "checkpoint-50"))
        self.assertEqual((9, "recorded_at_training"), (self.meta()["seed"], self.meta()["training_config_source"]))

    def test_export_without_a_record_says_so(self):
        ckpt = make_run(self.tmp / "old", {10: .1}) / "checkpoint-10"
        self.cli("--version-tag", "v3", "--export-checkpoint", ckpt)
        self.assertEqual("command_line_unverified", self.meta()["training_config_source"])


class RealRepeatTest(unittest.TestCase):
    SIZE = {"train_parquet": None, "val_parquet": None, "train_size": 600, "val_size": 100, **V3}

    def build(self, repeat):
        import test_planner_v3_data as t
        rows = [t.snapshot(name, *t.SCREENS[name], split=split) for split in ("train", "heldout") for name in t.SCREENS]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp) / "real.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            return bd.build_datasets(real_trees_paths=[path], real_train_repeat=repeat, **self.SIZE)

    def test_only_real_train_rows_are_repeated(self):
        (once, val), (thrice, val3) = self.build(1), self.build(3)
        self.assertEqual(val, val3)

        def keys(rows, copies=False):
            return sorted(json.dumps(r["messages"], ensure_ascii=False) for r in rows if ("repeat_copy" in r["meta"]) == copies)
        self.assertEqual(keys(once), keys(thrice))
        real = [r for r in once if r["meta"]["source"] == "cursor_real_tree"]
        self.assertTrue(real)
        self.assertEqual(sorted(keys(real) * 2), keys(thrice, copies=True))
        audit = bd.verify_gates(thrice, val, min_train=1, expected_val=100, max_prompt_tokens=400)
        self.assertEqual([], audit["errors"])

    def test_invalid_repeat(self):
        with self.assertRaises(ValueError):
            bd.build_datasets(real_train_repeat=0, **self.SIZE)


class EvalSliceTest(unittest.TestCase):
    def test_real_device_rows_are_scored_separately(self):
        import test_eval_planner as te
        records = [te.rec(te.BACK, te.BACK, source="cursor_real_tree"), te.rec(te.BACK, te.DONE, source="zh"), te.rec(te.BACK, te.BACK)]
        got = ev.summarize_records(records)["by_source"]
        self.assertEqual({"cursor_real_tree": 1.0, "zh": 0.0}, {k: m["exact_action_match"] for k, m in got.items()})


if __name__ == "__main__":
    unittest.main()
