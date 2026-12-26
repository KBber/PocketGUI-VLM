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
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
        "gguf_name": "pocketgui-planner-3b-q4_0.gguf",
        "batch_size": 4,
        "grad_accum": 4,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr": "1e-4",
        "epochs": 3,
    },
    "1.5b": {
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "gguf_name": "pocketgui-planner-1.5b-q4_0.gguf",
        "batch_size": 8,
        "grad_accum": 2,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr": "1e-4",
        "epochs": 3,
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
        f"--eval_steps 120 "
        f"--save_steps 120 "
        f"--save_total_limit 2 "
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


def build_plan(args: argparse.Namespace) -> Dict[str, object]:
    spec = MODEL_SPECS[args.model_size]
    base_model = str(spec["base_model"])
    assert_clean_base_model(base_model)
    gguf_name = str(spec["gguf_name"])
    work_root = Path(args.work_root) / f"b04_{args.model_size}"
    train_jsonl = Path(args.train_data)
    val_jsonl = Path(args.val_data)
    sft_dir = work_root / "lora_out"
    merged_dir = work_root / "merged_hf"
    artifact_dir = work_root / "artifacts"
    fp16_gguf = work_root / f"planner_{args.model_size}_f16.gguf"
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
    )
    merge_cmd = build_merge_command(base_model, sft_dir / "<latest_checkpoint>", merged_dir)
    quant_cmd = f"{Path(args.llama_dir) / 'build' / 'bin' / 'llama-quantize'} {fp16_gguf} {q4_0_gguf} Q4_0"

    return {
        "track": "B04-Planner",
        "model_size": args.model_size,
        "base_model": base_model,
        "clean_base_verified": True,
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
    p.add_argument("--train-data", type=Path, default=REPO_ROOT / "data" / "b04_planner_train.jsonl")
    p.add_argument("--val-data", type=Path, default=REPO_ROOT / "data" / "b04_planner_val.jsonl")
    p.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    p.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE_ROOT))
    p.add_argument("--llama-dir", type=Path, default=Path(DEFAULT_LLAMA_DIR))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", default="1e-4")
    p.add_argument("--max-length", type=int, default=640)
    p.add_argument("--dry-run", action="store_true", help="Print resolved Colab plan offline without GPU")
    args = p.parse_args(argv)

    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    if not args.train_data.is_file() or not args.val_data.is_file():
        raise FileNotFoundError(
            f"Missing training/validation datasets ({args.train_data}, {args.val_data}). "
            "Run scripts/build_b04_planner_data.py first."
        )

    gpu_name, vram_gb, dtype = detect_gpu_profile()
    print(f"[B04-Planner] GPU={gpu_name} ({vram_gb} GB), dtype={dtype}, model_size={args.model_size}")

    spec = MODEL_SPECS[args.model_size]
    base_model = str(spec["base_model"])
    gguf_name = str(spec["gguf_name"])
    work_root = args.work_root / f"b04_{args.model_size}"
    sft_dir = work_root / "lora_out"
    merged_dir = work_root / "merged_hf"
    artifact_dir = work_root / "artifacts"
    work_root.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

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
    )
    run_stream(sft_cmd)

    # 2. Locate latest LoRA checkpoint and merge
    ckpts = sorted(glob.glob(str(sft_dir / "v*" / "checkpoint-*")), key=os.path.getmtime)
    if not ckpts:
        ckpts = sorted(glob.glob(str(sft_dir / "checkpoint-*")), key=os.path.getmtime)
    if not ckpts:
        raise FileNotFoundError(f"No LoRA checkpoints produced under {sft_dir}")
    best_ckpt = Path(ckpts[-1])
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    run_stream(build_merge_command(base_model, best_ckpt, merged_dir))

    # 3. Convert to FP16 GGUF and quantize to Q4_0
    convert_py, quant_bin = ensure_llama_cpp(args.llama_dir)
    fp16_gguf = work_root / f"planner_{args.model_size}_f16.gguf"
    q4_0_gguf = artifact_dir / gguf_name
    run_stream(f"python3 {convert_py} {merged_dir} --outtype f16 --outfile {fp16_gguf}")
    run_stream(f"{quant_bin} {fp16_gguf} {q4_0_gguf} Q4_0")
    fp16_gguf.unlink(missing_ok=True)

    digest = sha256_file(q4_0_gguf)
    size_mb = round(q4_0_gguf.stat().st_size / (1024 * 1024), 2)
    (artifact_dir / "SHA256SUMS.txt").write_text(f"{digest}  {gguf_name}\n", encoding="utf-8")

    meta = {
        "track": "B04-Planner",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": dtype,
        "model_size": args.model_size,
        "base_model": base_model,
        "checkpoint": best_ckpt.name,
        "train_sha256": sha256_file(args.train_data),
        "val_sha256": sha256_file(args.val_data),
        "artifact": {"name": gguf_name, "size_mb": size_mb, "sha256": digest},
    }
    (artifact_dir / "b04_planner_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.drive_root.exists():
        drive_out = args.drive_root / "b04_planner_artifacts" / args.model_size
        drive_out.mkdir(parents=True, exist_ok=True)
        for fname in (gguf_name, "SHA256SUMS.txt", "b04_planner_meta.json"):
            src = artifact_dir / fname
            if src.is_file():
                shutil.copy2(src, drive_out / fname)
        print(f"[B04-Planner] Synced artifacts to {drive_out}")

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
