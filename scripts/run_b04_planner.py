#!/usr/bin/env python3
"""Colab L4 LoRA trainer & Q4_0 GGUF exporter for B04-Planner.

Trains strictly from CLEAN original `Qwen/Qwen2.5-3B-Instruct` (default) or
`Qwen/Qwen2.5-1.5B-Instruct` (`--model-size 1.5b` control group) — NEVER from
vision-skewed `pocketgui-3b` / `Qwen2.5-VL` weights.

Pipeline (Colab L4 / bfloat16 / ms-swift 4.x):
  1. Ensure `data/b04_planner_train.jsonl` & `data/b04_planner_val.jsonl` exist
     (or run `scripts/build_b04_planner_data.py` after pulling AndroidControl shards).
  2. Fine-tune LoRA with `swift sft --tuner_type lora --template qwen2_5`.
  3. Merge LoRA with `swift export --merge_lora true`.
  4. Convert merged HF checkpoint -> FP16 GGUF -> quantize to `Q4_0`:
     - `--model-size 3b`   -> `pocketgui-planner-3b-q4_0.gguf`
     - `--model-size 1.5b` -> `pocketgui-planner-1.5b-q4_0.gguf`
  5. Record `SHA256SUMS.txt` and `b04_planner_meta.json`, then sync artifacts to Drive.

Use `--dry-run` for 100% offline verification without GPU or Colab.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("USE_HF", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/pocketgui_vlm"
DEFAULT_WORK_ROOT = "/content/b04_planner_work"
DEFAULT_LLAMA_DIR = "/content/llama.cpp"

MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "3b": {
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "gguf_name": "pocketgui-planner-v2-3b-q4_0.gguf",
        "batch_size": 4,
        "grad_accum": 4,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr": "1e-4",
        "epochs": 2,
    },
    "1.5b": {
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "gguf_name": "pocketgui-planner-v2-1.5b-q4_0.gguf",
        "batch_size": 8,
        "grad_accum": 2,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr": "1e-4",
        "epochs": 2,
    },
}


def assert_clean_base_model(base_model: str) -> None:
    """Guardrail: refuse vision-SFT or VL checkpoints as B04-Planner base weights."""
    low = base_model.lower()
    if "vl" in low or "pocketgui" in low:
        raise ValueError(
            f"Refusing non-clean base model {base_model!r}; B04-Planner must start from clean "
            "Qwen/Qwen2.5-3B-Instruct or Qwen/Qwen2.5-1.5B-Instruct."
        )


def run_stream(cmd: str, *, env: Optional[Dict[str, str]] = None) -> None:
    print(f"\n$ {cmd}", flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=merged,
    )
    assert proc.stdout is not None
    for ln in proc.stdout:
        print(ln, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {cmd}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_gpu_profile() -> Tuple[str, float, str]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("B04-Planner training requires a CUDA GPU (recommended: Colab L4).")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    dtype = "bfloat16" if (torch.cuda.is_bf16_supported() and "T4" not in gpu_name) else "float16"
    return gpu_name, vram_gb, dtype


def build_sft_command(
    *,
    model_size: str,
    train_jsonl: Path,
    val_jsonl: Path,
    output_dir: Path,
    dtype: str = "bfloat16",
    epochs: Optional[int] = None,
    lr: Optional[str] = None,
    max_length: int = 640,
    eval_steps: int = 100,
    save_steps: int = 100,
    save_total_limit: int = 6,
) -> str:
    spec = MODEL_SPECS[model_size]
    base_model = str(spec["base_model"])
    assert_clean_base_model(base_model)
    return (
        f"USE_HF=1 HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"swift sft "
        f"--use_hf true "
        f"--model {base_model} "
        f"--template qwen2_5 "
        f"--tuner_type lora "
        f"--torch_dtype {dtype} "
        f"--attn_impl sdpa "
        f"--gradient_checkpointing false "
        f"--dataset {train_jsonl} "
        f"--val_dataset {val_jsonl} "
        f"--num_train_epochs {epochs or spec['epochs']} "
        f"--per_device_train_batch_size {spec['batch_size']} "
        f"--per_device_eval_batch_size {int(spec['batch_size']) * 2} "
        f"--gradient_accumulation_steps {spec['grad_accum']} "
        f"--learning_rate {lr or spec['lr']} "
        f"--lora_rank {spec['lora_rank']} "
        f"--lora_alpha {spec['lora_alpha']} "
        f"--target_modules all-linear "
        f"--max_length {max_length} "
        f"--warmup_ratio 0.05 "
        f"--dataloader_num_workers 4 "
        f"--logging_steps 20 "
        f"--eval_steps {eval_steps} "
        f"--save_steps {save_steps} "
        f"--save_total_limit {save_total_limit} "
        f"--load_best_model_at_end true "
        f"--metric_for_best_model eval_loss "
        f"--output_dir {output_dir}"
    )


def build_merge_command(base_model: str, adapter_dir: Path, merged_dir: Path) -> str:
    assert_clean_base_model(base_model)
    return (
        f"USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 "
        f"swift export "
        f"--use_hf true "
        f"--model {base_model} "
        f"--adapters {adapter_dir} "
        f"--merge_lora true "
        f"--output_dir {merged_dir}"
    )


def ensure_llama_cpp(llama_dir: Path) -> Tuple[Path, Path]:
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        run_stream(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {llama_dir}")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        run_stream(
            f"cmake -S {llama_dir} -B {llama_dir}/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF && "
            f"cmake --build {llama_dir}/build --config Release -j $(nproc) --target llama-quantize"
        )
    return llama_dir / "convert_hf_to_gguf.py", quant_bin


def _validate_adapter_dir(ckpt_dir: Path) -> Path:
    """Ensure checkpoint directory exists and contains valid LoRA adapter artifacts."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    cfg = ckpt_dir / "adapter_config.json"
    if not cfg.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {ckpt_dir}")
    for weight_name in ("adapter_model.safetensors", "adapter_model.bin"):
        wpath = ckpt_dir / weight_name
        if wpath.is_file() and wpath.stat().st_size > 0:
            return wpath
    raise FileNotFoundError(f"Missing non-empty adapter weights (safetensors/bin) in {ckpt_dir}")


def _extract_step_num(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)$", path.name)
    return int(m.group(1)) if m else -1


def resolve_best_checkpoint(
    sft_dir: Path,
    *,
    allow_last_fallback: bool = False,
) -> Dict[str, Any]:
    """Deterministically resolve `best_model_checkpoint` from `trainer_state.json` and validate it.

    Never selects checkpoints by filesystem mtime. Raises an explicit error if
    `trainer_state.json` or its `best_model_checkpoint` is missing/invalid unless
    `allow_last_fallback=True` is explicitly requested.
    """
    state_files = sorted(sft_dir.rglob("trainer_state.json"))
    parsed_states: List[Tuple[int, Path, Dict[str, Any]]] = []
    for sf in state_files:
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            step = int(data.get("global_step") or 0)
            # Prefer root run trainer_state over nested checkpoint trainer_state on equal step
            depth_bias = -len(sf.relative_to(sft_dir).parts)
            parsed_states.append((step * 100 + depth_bias, sf, data))

    if parsed_states:
        parsed_states.sort(key=lambda t: (t[0], str(t[1])))
        _, state_path, state = parsed_states[-1]
        raw_best = state.get("best_model_checkpoint")
        if isinstance(raw_best, str) and raw_best.strip():
            cand = Path(raw_best)
            if not cand.is_dir():
                # Relocate by checkpoint basename inside the trainer_state run directory if moved
                relocated = state_path.parent / cand.name
                if relocated.is_dir():
                    cand = relocated
            adapter_path = _validate_adapter_dir(cand)
            return {
                "selection_mode": "trainer_state_best_model_checkpoint",
                "checkpoint_dir": cand,
                "checkpoint_name": cand.name,
                "checkpoint_step": _extract_step_num(cand),
                "best_metric_name": "eval_loss",
                "best_metric_value": state.get("best_metric"),
                "best_global_step": state.get("best_global_step"),
                "final_global_step": state.get("global_step"),
                "trainer_state_path": str(state_path),
                "trainer_state_sha256": sha256_file(state_path),
                "log_history": list(state.get("log_history") or []),
                "adapter_weight_file": adapter_path.name,
                "adapter_weight_sha256": sha256_file(adapter_path),
            }

    if not allow_last_fallback:
        raise RuntimeError(
            f"Could not resolve valid `best_model_checkpoint` from trainer_state.json under {sft_dir}. "
            "Ensure `--load_best_model_at_end true --metric_for_best_model eval_loss` completed, "
            "or pass --allow-last-checkpoint-fallback explicitly."
        )

    ckpts = [Path(p) for p in sft_dir.rglob("checkpoint-*") if Path(p).is_dir() and _extract_step_num(Path(p)) >= 0]
    if not ckpts:
        raise FileNotFoundError(f"No LoRA checkpoints produced under {sft_dir}")
    ckpts.sort(key=lambda p: (_extract_step_num(p), str(p)))
    chosen = ckpts[-1]
    adapter_path = _validate_adapter_dir(chosen)
    return {
        "selection_mode": "fallback_max_step",
        "checkpoint_dir": chosen,
        "checkpoint_name": chosen.name,
        "checkpoint_step": _extract_step_num(chosen),
        "best_metric_name": None,
        "best_metric_value": None,
        "best_global_step": None,
        "final_global_step": _extract_step_num(chosen),
        "trainer_state_path": None,
        "trainer_state_sha256": None,
        "log_history": [],
        "adapter_weight_file": adapter_path.name,
        "adapter_weight_sha256": sha256_file(adapter_path),
    }


def _resolve_gguf_name(args: argparse.Namespace) -> str:
    explicit = getattr(args, "gguf_name", "") or ""
    if explicit.strip():
        return explicit.strip()
    version_tag = getattr(args, "version_tag", "v2").strip()
    if version_tag == "v1":
        return f"pocketgui-planner-{args.model_size}-q4_0.gguf"
    return f"pocketgui-planner-{version_tag}-{args.model_size}-q4_0.gguf"


def build_plan(args: argparse.Namespace) -> Dict[str, object]:
    spec = MODEL_SPECS[args.model_size]
    base_model = str(spec["base_model"])
    assert_clean_base_model(base_model)
    gguf_name = _resolve_gguf_name(args)
    version_tag = getattr(args, "version_tag", "v2")
    work_root = Path(args.work_root) / f"b04_{version_tag}_{args.model_size}"
    train_jsonl = Path(args.train_data)
    val_jsonl = Path(args.val_data)
    sft_dir = work_root / "lora_out"
    merged_dir = work_root / "merged_hf"
    artifact_dir = work_root / "artifacts"
    fp16_gguf = work_root / f"planner_{version_tag}_{args.model_size}_f16.gguf"
    q4_0_gguf = artifact_dir / gguf_name

    sft_cmd = build_sft_command(
        model_size=args.model_size,
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        output_dir=sft_dir,
        dtype="bfloat16",
        epochs=args.epochs,
        lr=args.lr,
        max_length=args.max_length,
        eval_steps=getattr(args, "eval_steps", 100),
        save_steps=getattr(args, "save_steps", 100),
        save_total_limit=getattr(args, "save_total_limit", 6),
    )
    merge_cmd = build_merge_command(base_model, sft_dir / "<trainer_state:best_model_checkpoint>", merged_dir)
    quant_cmd = f"{Path(args.llama_dir) / 'build' / 'bin' / 'llama-quantize'} {fp16_gguf} {q4_0_gguf} Q4_0"

    return {
        "track": f"B04-Planner-{version_tag}",
        "version_tag": version_tag,
        "model_size": args.model_size,
        "base_model": base_model,
        "clean_base_verified": True,
        "checkpoint_selection": "trainer_state.json:best_model_checkpoint",
        "epochs": args.epochs,
        "save_total_limit": getattr(args, "save_total_limit", 6),
        "use_hf": os.environ.get("USE_HF", "1"),
        "hf_transfer": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1"),
        "train_data": str(train_jsonl.as_posix()),
        "val_data": str(val_jsonl.as_posix()),
        "expected_artifact": gguf_name,
        "sft_cmd": sft_cmd,
        "merge_cmd": merge_cmd,
        "quant_cmd": quant_cmd,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-size", choices=("3b", "1.5b"), default="3b",
                   help="Clean Qwen2.5-Instruct size: 3b (primary) or 1.5b (control)")
    p.add_argument("--version-tag", default="v2", help="Version tag for independent artifact naming (default: v2)")
    p.add_argument("--gguf-name", default="", help="Optional explicit output GGUF filename override")
    p.add_argument("--train-data", type=Path, default=REPO_ROOT / "data" / "b04_planner_train.jsonl")
    p.add_argument("--val-data", type=Path, default=REPO_ROOT / "data" / "b04_planner_val.jsonl")
    p.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    p.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE_ROOT))
    p.add_argument("--llama-dir", type=Path, default=Path(DEFAULT_LLAMA_DIR))
    p.add_argument("--epochs", type=int, default=2, help="Training epochs (default: 2 for B04-v2 first control)")
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=6, help="Retain all intermediate checkpoints across epochs")
    p.add_argument("--lr", default="1e-4")
    p.add_argument("--max-length", type=int, default=640)
    p.add_argument("--export-checkpoint", type=Path, default=None,
                   help="Optional explicit checkpoint directory to export (skips SFT; verifies adapter files)")
    p.add_argument("--cu-before", type=float, default=None, help="Optional Colab CU balance before run")
    p.add_argument("--cu-after", type=float, default=None, help="Optional Colab CU balance after run")
    p.add_argument("--allow-last-checkpoint-fallback", action="store_true",
                   help="Allow falling back to highest-step checkpoint if trainer_state.json lacks best_model_checkpoint")
    p.add_argument("--dry-run", action="store_true", help="Print resolved Colab plan offline without GPU")
    args = p.parse_args(argv)

    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    if sys.platform == "win32":
        raise RuntimeError(
            "Local Windows model training/quantization is strictly forbidden. "
            "Run scripts/run_b04_planner.py on Colab L4 Linux GPU only (or pass --dry-run offline)."
        )

    if not args.train_data.is_file() or not args.val_data.is_file():
        raise FileNotFoundError(
            f"Missing training/validation datasets ({args.train_data}, {args.val_data}). "
            "Run scripts/build_b04_planner_data.py first."
        )

    gpu_name, vram_gb, dtype = detect_gpu_profile()
    print(f"[B04-Planner-{args.version_tag}] GPU={gpu_name} ({vram_gb} GB), dtype={dtype}, model_size={args.model_size}")

    spec = MODEL_SPECS[args.model_size]
    base_model = str(spec["base_model"])
    gguf_name = _resolve_gguf_name(args)
    work_root = args.work_root / f"b04_{args.version_tag}_{args.model_size}"
    sft_dir = work_root / "lora_out"
    merged_dir = work_root / "merged_hf"
    artifact_dir = work_root / "artifacts"
    work_root.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    import time as _time
    t_train0 = _time.perf_counter()
    if args.export_checkpoint is not None:
        adapter_path = _validate_adapter_dir(args.export_checkpoint)
        ckpt_info = {
            "selection_mode": "explicit_export_checkpoint",
            "checkpoint_dir": args.export_checkpoint,
            "checkpoint_name": args.export_checkpoint.name,
            "checkpoint_step": _extract_step_num(args.export_checkpoint),
            "best_metric_name": "independent_action_eval",
            "best_metric_value": None,
            "best_global_step": _extract_step_num(args.export_checkpoint),
            "final_global_step": _extract_step_num(args.export_checkpoint),
            "trainer_state_path": None,
            "trainer_state_sha256": None,
            "log_history": [],
            "adapter_weight_file": adapter_path.name,
            "adapter_weight_sha256": sha256_file(adapter_path),
        }
        train_wall_sec = 0.0
    else:
        # 1. LoRA SFT
        sft_cmd = build_sft_command(
            model_size=args.model_size,
            train_jsonl=args.train_data,
            val_jsonl=args.val_data,
            output_dir=sft_dir,
            dtype=dtype,
            epochs=args.epochs,
            lr=args.lr,
            max_length=args.max_length,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
        )
        run_stream(sft_cmd)
        train_wall_sec = round(_time.perf_counter() - t_train0, 1)

        # 2. Deterministically resolve & validate best_model_checkpoint from trainer_state.json
        ckpt_info = resolve_best_checkpoint(
            sft_dir,
            allow_last_fallback=bool(args.allow_last_checkpoint_fallback),
        )
    best_ckpt = Path(ckpt_info["checkpoint_dir"])
    print(
        f"[B04-Planner-{args.version_tag}] Selected checkpoint: {best_ckpt} "
        f"(mode={ckpt_info['selection_mode']}, best_metric={ckpt_info['best_metric_value']})",
        flush=True,
    )
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    run_stream(build_merge_command(base_model, best_ckpt, merged_dir))

    # 3. Convert to FP16 GGUF and quantize to Q4_0
    convert_py, quant_bin = ensure_llama_cpp(args.llama_dir)
    fp16_gguf = work_root / f"planner_{args.version_tag}_{args.model_size}_f16.gguf"
    q4_0_gguf = artifact_dir / gguf_name
    run_stream(f"python3 {convert_py} {merged_dir} --outtype f16 --outfile {fp16_gguf}")
    run_stream(f"{quant_bin} {fp16_gguf} {q4_0_gguf} Q4_0")
    fp16_gguf.unlink(missing_ok=True)

    digest = sha256_file(q4_0_gguf)
    size_mb = round(q4_0_gguf.stat().st_size / (1024 * 1024), 2)
    (artifact_dir / "SHA256SUMS.txt").write_text(f"{digest}  {gguf_name}\n", encoding="utf-8")

    meta_name = f"b04_planner_{args.version_tag}_meta.json"
    meta = {
        "track": f"B04-Planner-{args.version_tag}",
        "version_tag": args.version_tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": dtype,
        "model_size": args.model_size,
        "base_model": base_model,
        "epochs": args.epochs,
        "train_wall_sec": train_wall_sec,
        "cu_before": args.cu_before,
        "cu_after": args.cu_after,
        "cu_used": round(args.cu_before - args.cu_after, 3) if (args.cu_before is not None and args.cu_after is not None) else None,
        "checkpoint": best_ckpt.name,
        "training_curve": ckpt_info.get("log_history", []),
        "weight_provenance": {
            "base_model": base_model,
            "checkpoint_selection_mode": ckpt_info["selection_mode"],
            "selected_checkpoint_name": ckpt_info["checkpoint_name"],
            "selected_checkpoint_step": ckpt_info["checkpoint_step"],
            "best_metric_name": ckpt_info["best_metric_name"],
            "best_metric_value": ckpt_info["best_metric_value"],
            "best_global_step": ckpt_info["best_global_step"],
            "final_global_step": ckpt_info["final_global_step"],
            "trainer_state_sha256": ckpt_info["trainer_state_sha256"],
            "adapter_weight_file": ckpt_info["adapter_weight_file"],
            "adapter_weight_sha256": ckpt_info["adapter_weight_sha256"],
            "quant_type": "Q4_0",
            "gguf_name": gguf_name,
            "gguf_sha256": digest,
        },
        "train_sha256": sha256_file(args.train_data),
        "val_sha256": sha256_file(args.val_data),
        "artifact": {"name": gguf_name, "size_mb": size_mb, "sha256": digest},
    }
    (artifact_dir / meta_name).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.drive_root.exists():
        drive_out = args.drive_root / f"b04_planner_{args.version_tag}_artifacts" / args.model_size
        drive_out.mkdir(parents=True, exist_ok=True)
        for fname in (gguf_name, "SHA256SUMS.txt", meta_name):
            src = artifact_dir / fname
            if src.is_file():
                shutil.copy2(src, drive_out / fname)
        print(f"[B04-Planner-{args.version_tag}] Synced artifacts to {drive_out}")

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
