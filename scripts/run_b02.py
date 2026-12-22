#!/usr/bin/env python3
"""
B02 runner for Colab:
  1. Small-scale GRPO from /content/sft_merged using fixed plugins/grpo_rewards.py (hit=1.0, missing point=0.0)
     on zero-leakage train_b02_grpo.jsonl (1,028 rows, 100% unseen by SFT & Eval).
     Fixed beta=0.01, --freeze_vit true, MAX_PIXELS=301056 per log.md B02 protocol.
  2. Merge & evaluate SFT vs B02_GRPO on zero-leakage val_b02_unseen_sft.jsonl (300 rows)
     under standard decoding (160 tok) and short-output decoding (64 tok, preserving <answer>...</answer>).
"""
import glob
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
import torch

os.environ["USE_HF"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

DRIVE_ROOT = "/content/drive/MyDrive/pocketgui_vlm"
LOCAL_DATA = "/content/data"
SFT_DIR = "/content/sft_merged"


def run_stream(cmd: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for ln in proc.stdout:
        print(ln, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {cmd}")


def main() -> None:
    assert torch.cuda.is_available(), "B02 requires GPU (L4/A100 recommended)"
    assert os.path.exists(f"{SFT_DIR}/config.json"), f"未找到 {SFT_DIR}，请先运行 run_b01.py"
    for fn in ("train_b02_grpo.jsonl", "val_b02_unseen_sft.jsonl"):
        src = f"{DRIVE_ROOT}/data/{fn}"
        dst = f"{LOCAL_DATA}/{fn}"
        if not os.path.exists(dst):
            assert os.path.exists(src), f"Missing {src}"
            shutil.copy2(src, dst)

    import swift
    import transformers

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    dtype = "bfloat16" if (torch.cuda.is_bf16_supported() and "T4" not in gpu_name) else "float16"
    num_gen = 6 if "A100" in gpu_name else (4 if "L4" in gpu_name else 2)
    bs = 2 if ("L4" in gpu_name or "A100" in gpu_name) else 1
    ga = 4 if bs == 2 else 8
    max_steps = int(os.environ.get("B02_MAX_STEPS", "150"))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    b02_out = f"{DRIVE_ROOT}/outputs/grpo_b02_{ts}"
    b02_eval = f"{DRIVE_ROOT}/eval/b02_{ts}"
    os.makedirs(b02_out, exist_ok=True)
    os.makedirs(b02_eval, exist_ok=True)

    print(
        f"=== B02 Start | GPU={gpu_name} ({vram_gb:.1f} GB) | dtype={dtype} | "
        f"max_steps={max_steps} | num_gen={num_gen} | bs={bs} | ga={ga} ===",
        flush=True,
    )

    t_train = time.perf_counter()
    grpo_cmd = (
        f"MAX_PIXELS=301056 USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONPATH={DRIVE_ROOT} "
        f"swift rlhf "
        f"--rlhf_type grpo "
        f"--use_hf true "
        f"--model {SFT_DIR} "
        f"--template qwen2_5_vl "
        f"--quant_bits 4 "
        f"--bnb_4bit_compute_dtype {dtype} "
        f"--torch_dtype {dtype} "
        f"--external_plugins {DRIVE_ROOT}/plugins/grpo_rewards.py "
        f"--reward_funcs format gui_grounding "
        f"--reward_weights 0.3 0.7 "
        f"--dataset {LOCAL_DATA}/train_b02_grpo.jsonl "
        f"--max_steps {max_steps} "
        f"--num_generations {num_gen} "
        f"--max_completion_length 256 "
        f"--per_device_train_batch_size {bs} "
        f"--gradient_accumulation_steps {ga} "
        f"--gradient_checkpointing true "
        f"--learning_rate 5e-6 "
        f"--lora_rank 16 "
        f"--lora_alpha 32 "
        f"--target_modules all-linear "
        f"--freeze_vit true "
        f"--beta 0.01 "
        f"--temperature 0.9 "
        f"--logging_steps 5 "
        f"--save_steps 50 "
        f"--save_total_limit 2 "
        f"--output_dir {b02_out}"
    )
    run_stream(grpo_cmd)
    train_sec = round(time.perf_counter() - t_train, 1)

    b02_ckpts = sorted(glob.glob(f"{b02_out}/v*/checkpoint-*"), key=os.path.getmtime)
    assert b02_ckpts, f"No checkpoint found in {b02_out}"
    b02_merged = "/content/grpo_b02_merged"
    run_stream(
        f"rm -rf {b02_merged} && USE_HF=1 swift export "
        f"--model {SFT_DIR} --adapters {b02_ckpts[-1]} --merge_lora true --output_dir {b02_merged}"
    )

    t_eval = time.perf_counter()
    for tag, mdir, max_tok in (
        ("sft_160", SFT_DIR, 160),
        ("b02_grpo_160", b02_merged, 160),
        ("b02_grpo_64", b02_merged, 64),
    ):
        run_stream(
            f"PYTHONPATH={DRIVE_ROOT} python3 {DRIVE_ROOT}/eval/eval_t1.py "
            f"--backend hf --mode finetuned --model {mdir} "
            f"--eval-jsonl {LOCAL_DATA}/val_b02_unseen_sft.jsonl --image-root {LOCAL_DATA}/images "
            f"--dtype {dtype} --max-pixels 301056 --max-new-tokens {max_tok} "
            f"--out {b02_eval}/{tag}.jsonl"
        )
    eval_sec = round(time.perf_counter() - t_eval, 1)

    run_stream(
        f"PYTHONPATH={DRIVE_ROOT} python3 {DRIVE_ROOT}/eval/eval_t1.py --analyze "
        f'--stage "SFT_160={b02_eval}/sft_160.jsonl" '
        f'--stage "B02_GRPO_160={b02_eval}/b02_grpo_160.jsonl" '
        f'--stage "B02_GRPO_64={b02_eval}/b02_grpo_64.jsonl" '
        f"--compare-a {b02_eval}/sft_160.jsonl --compare-b {b02_eval}/b02_grpo_160.jsonl "
        f"--report-out {b02_eval}/report.md"
    )

    meta = {
        "task": "B02",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "dtype": dtype,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ms_swift": getattr(swift, "__version__", "unknown"),
        "train_dataset": "train_b02_grpo.jsonl (1028)",
        "val_dataset": "val_b02_unseen_sft.jsonl (300)",
        "max_steps": max_steps,
        "num_generations": num_gen,
        "bs": bs,
        "ga": ga,
        "beta": 0.01,
        "freeze_vit": True,
        "max_pixels": 301056,
        "train_wall_sec": train_sec,
        "eval_wall_sec": eval_sec,
        "ckpt_dir": b02_ckpts[-1],
        "eval_dir": b02_eval,
    }
    with open(f"{b02_eval}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n=== B02 完成！训练 {train_sec}s | 验证 {eval_sec}s | 报告: {b02_eval}/report.md ===", flush=True)


if __name__ == "__main__":
    main()
