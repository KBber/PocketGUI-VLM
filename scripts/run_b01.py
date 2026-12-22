#!/usr/bin/env python3
"""B01 runner for Colab: HF fast transfer (USE_HF=1 + hf_transfer), live streaming, full metadata."""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
import torch

os.environ["USE_HF"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

DRIVE_ROOT = "/content/drive/MyDrive/pocketgui_vlm"
LOCAL_DATA = "/content/data"
os.makedirs(LOCAL_DATA, exist_ok=True)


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
    assert torch.cuda.is_available(), "B01 requires GPU (L4/T4/A100)"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    eval_dtype = "bfloat16" if (torch.cuda.is_bf16_supported() and "T4" not in gpu_name) else "float16"

    try:
        import hf_transfer  # noqa: F401
        import swift
        import transformers
    except ImportError:
        run_stream('pip install -q -U "ms-swift>=3.5.0" hf_transfer bitsandbytes qwen-vl-utils accelerate Pillow tqdm')
        import swift
        import transformers

    print(
        f"GPU: {gpu_name} ({vram_gb:.1f} GB) | dtype={eval_dtype} | USE_HF=1 | HF_TRANSFER=1 | "
        f"torch={torch.__version__} | transformers={transformers.__version__} | "
        f"ms-swift={getattr(swift, '__version__', 'unknown')}",
        flush=True,
    )

    for fn in ("eval_gui.jsonl", "val_b02_unseen_sft.jsonl", "train_b02_grpo.jsonl"):
        src = f"{DRIVE_ROOT}/data/{fn}"
        dst = f"{LOCAL_DATA}/{fn}"
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    if not os.path.exists(f"{LOCAL_DATA}/images"):
        run_stream(f"tar -xzf {DRIVE_ROOT}/data/images.tar.gz -C {LOCAL_DATA}")

    # Pre-download base model fast via huggingface_hub + hf_transfer so swift export uses local SSD directly
    base_local = "/content/base_model"
    if not os.path.exists(f"{base_local}/config.json"):
        print("\n>>> 极速拉取 Qwen/Qwen2.5-VL-3B-Instruct 到本地 SSD (hf_transfer)...", flush=True)
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="Qwen/Qwen2.5-VL-3B-Instruct", local_dir=base_local)

    sft_dir = "/content/sft_merged"
    grpo_dir = "/content/final_merged"

    if not os.path.exists(f"{sft_dir}/config.json"):
        ckpts = sorted(glob.glob(f"{DRIVE_ROOT}/outputs/sft_os_atlas/v*/checkpoint-*"), key=os.path.getmtime)
        assert ckpts, "未找到 Drive 中的 sft_os_atlas checkpoint"
        run_stream(
            f"USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 swift export "
            f"--model {base_local} --adapters {ckpts[-1]} --merge_lora true --output_dir {sft_dir}"
        )

    if not os.path.exists(f"{grpo_dir}/config.json"):
        ckpts = sorted(glob.glob(f"{DRIVE_ROOT}/outputs/grpo_os_atlas/v*/checkpoint-*"), key=os.path.getmtime)
        assert ckpts, "未找到 Drive 中的 grpo_os_atlas checkpoint"
        run_stream(
            f"USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 swift export "
            f"--model {sft_dir} --adapters {ckpts[-1]} --merge_lora true --output_dir {grpo_dir}"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"{DRIVE_ROOT}/eval/b01_{ts}"
    os.makedirs(run_dir, exist_ok=True)
    t_all = time.perf_counter()

    for stage, mdir in (("sft", sft_dir), ("grpo", grpo_dir)):
        t0 = time.perf_counter()
        run_stream(
            f"PYTHONPATH={DRIVE_ROOT} python3 {DRIVE_ROOT}/eval/eval_t1.py "
            f"--backend hf --mode finetuned --model {mdir} "
            f"--eval-jsonl {LOCAL_DATA}/eval_gui.jsonl --image-root {LOCAL_DATA}/images "
            f"--dtype {eval_dtype} --max-pixels 301056 --max-new-tokens 160 "
            f"--out {run_dir}/{stage}.jsonl"
        )
        print(f">>> [B01] {stage} 完成，耗时 {time.perf_counter() - t0:.1f}s", flush=True)

    run_stream(
        f"PYTHONPATH={DRIVE_ROOT} python3 {DRIVE_ROOT}/eval/eval_t1.py --analyze "
        f'--stage "SFT={run_dir}/sft.jsonl" --stage "GRPO_old={run_dir}/grpo.jsonl" '
        f"--compare-a {run_dir}/sft.jsonl --compare-b {run_dir}/grpo.jsonl "
        f"--report-out {run_dir}/report.md"
    )

    meta = {
        "task": "B01",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "dtype": eval_dtype,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ms_swift": getattr(swift, "__version__", "unknown"),
        "eval_jsonl": "eval_gui.jsonl (locked 400)",
        "max_pixels": 301056,
        "max_new_tokens": 160,
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
        "run_dir": run_dir,
    }
    with open(f"{run_dir}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n=== B01 完成！报告与元数据已写入: {run_dir} ===", flush=True)


if __name__ == "__main__":
    main()
