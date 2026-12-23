#!/usr/bin/env python3
"""
B03 Colab All-in-One Trainer & GGUF Exporter (`--stage all|text|vision`).

Covers both B03 deliverables:
  1. Stage `text` (B03-Text):
     - Builds deterministic zero-leakage dataset via `scripts/build_b03_text_data.py`
       (verified 0 overlap against locked `eval/e0_benchmark.jsonl` & `eval/e0_smoke.jsonl`).
     - Fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` with LoRA (`ms-swift sft`) across all 3
       PocketGUI text-routing dialects (`e0_text`, `router.select_prompt`, `social_agent`).
     - Merges LoRA -> converts to FP16 GGUF -> quantizes to `pocketgui-router-1.5b-q4_k_m.gguf`
       and `pocketgui-router-1.5b-q4_0.gguf`.
     - Optionally runs an immediate host pre-check on `eval/e0_benchmark.jsonl` via local
       `llama-server` to verify `c07_gate_pass` & `false_accept_ci95_upper <= 0.02` on Colab.
  2. Stage `vision` (B03-Vision):
     - Locates or merges the 3B VLM checkpoint (`B02_GRPO` or `SFT`), converts to FP16 GGUF,
       and quantizes `pocketgui-3b-q4_0.gguf` (+ `mmproj-q8_0.gguf`) to unlock Adreno 740
       OpenCL fast `Q4_0` kernels on Xiaomi 13.

Network & I/O optimized:
  - Forces `USE_HF=1` and `HF_HUB_ENABLE_HF_TRANSFER=1` for high-speed Hugging Face pulls.
  - Performs heavy training/quantization on local `/content` SSD, syncing only final GGUFs,
    `SHA256SUMS.txt`, and `b03_meta.json` to Google Drive.
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("USE_HF", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/pocketgui_vlm"
DEFAULT_WORK_ROOT = "/content/b03_work"
DEFAULT_LLAMA_DIR = "/content/llama.cpp"
BASE_TEXT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def run_stream(cmd: str, *, env: Optional[Dict[str, str]] = None) -> None:
    print(f"\n$ {cmd}", flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=merged_env,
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
        raise RuntimeError("B03 Colab training requires a CUDA GPU (L4 / A100 / T4).")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    dtype = "bfloat16" if (torch.cuda.is_bf16_supported() and "T4" not in gpu_name) else "float16"
    return gpu_name, vram_gb, dtype


def build_text_sft_command(
    *,
    base_model: str,
    train_jsonl: Path,
    val_jsonl: Path,
    output_dir: Path,
    dtype: str = "bfloat16",
    epochs: int = 3,
    lr: str = "1e-4",
    batch_size: int = 8,
    grad_accum: int = 2,
    lora_rank: int = 16,
    lora_alpha: int = 32,
) -> str:
    return (
        f"USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 "
        f"swift sft "
        f"--use_hf true "
        f"--model {base_model} "
        f"--template qwen2_5 "
        f"--train_type lora "
        f"--torch_dtype {dtype} "
        f"--dataset {train_jsonl} "
        f"--val_dataset {val_jsonl} "
        f"--num_train_epochs {epochs} "
        f"--per_device_train_batch_size {batch_size} "
        f"--per_device_eval_batch_size {batch_size} "
        f"--gradient_accumulation_steps {grad_accum} "
        f"--learning_rate {lr} "
        f"--lora_rank {lora_rank} "
        f"--lora_alpha {lora_alpha} "
        f"--target_modules all-linear "
        f"--max_length 1024 "
        f"--warmup_ratio 0.05 "
        f"--logging_steps 10 "
        f"--eval_steps 50 "
        f"--save_steps 50 "
        f"--save_total_limit 2 "
        f"--output_dir {output_dir}"
    )


def ensure_llama_cpp(llama_dir: Path, *, build_server: bool = True) -> Tuple[Path, Path, Optional[Path]]:
    """Ensure `convert_hf_to_gguf.py`, `llama-quantize`, and optional `llama-server` exist."""
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        run_stream(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {llama_dir}")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    server_bin = llama_dir / "build" / "bin" / "llama-server"
    targets = ["llama-quantize"] + (["llama-server"] if build_server else [])
    if not quant_bin.is_file() or (build_server and not server_bin.is_file()):
        run_stream(
            f"cmake -S {llama_dir} -B {llama_dir}/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF && "
            f"cmake --build {llama_dir}/build --config Release -j $(nproc) --target {' '.join(targets)}"
        )
    return llama_dir / "convert_hf_to_gguf.py", quant_bin, (server_bin if build_server else None)


def resolve_vision_merged_dir(explicit_dir: str, drive_root: Path, work_root: Path) -> Path:
    """Locate an existing merged 3B VLM directory or merge the latest B02/SFT checkpoint."""
    candidates_dirs = [
        Path(explicit_dir) if explicit_dir else None,
        Path("/content/grpo_b02_merged"),
        Path("/content/sft_merged"),
        drive_root / "merged_models" / "grpo_b02_merged",
        drive_root / "merged_models" / "sft_merged",
    ]
    for c in candidates_dirs:
        if c is not None and (c / "config.json").is_file():
            return c

    # Auto-merge from Drive checkpoints if local `/content/*_merged` is absent on a fresh runtime
    b02_ckpts = sorted(glob.glob(str(drive_root / "outputs" / "grpo_b02_*" / "v*" / "checkpoint-*")), key=os.path.getmtime)
    sft_ckpts = sorted(glob.glob(str(drive_root / "outputs" / "sft_*" / "v*" / "checkpoint-*")), key=os.path.getmtime)
    if sft_ckpts:
        sft_merged = work_root / "sft_merged"
        if not (sft_merged / "config.json").is_file():
            run_stream(
                f"USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 swift export "
                f"--use_hf true --model Qwen/Qwen2.5-VL-3B-Instruct "
                f"--adapters {sft_ckpts[-1]} --merge_lora true --output_dir {sft_merged}"
            )
        if b02_ckpts:
            b02_merged = work_root / "grpo_b02_merged"
            run_stream(
                f"rm -rf {b02_merged} && USE_HF=1 swift export "
                f"--model {sft_merged} --adapters {b02_ckpts[-1]} --merge_lora true --output_dir {b02_merged}"
            )
            return b02_merged
        return sft_merged

    raise FileNotFoundError(
        "Could not locate merged 3B VLM weights (/content/grpo_b02_merged or /content/sft_merged). "
        "Pass --vision-model-dir explicitly."
    )


def run_host_c07_precheck(
    server_bin: Path,
    gguf_path: Path,
    code_root: Path,
    out_dir: Path,
    model_tag: str,
    port: int = 18080,
) -> Dict:
    """Run locked 360-case C07 benchmark on Colab host CPU before pushing GGUF to Xiaomi 13."""
    benchmark = code_root / "eval" / "e0_benchmark.jsonl"
    e0_script = code_root / "eval" / "e0_text.py"
    if not benchmark.is_file() or not e0_script.is_file():
        return {"skipped": True, "reason": "missing_e0_files"}

    log_f = out_dir.parent / f"host_server_{model_tag}.log"
    with log_f.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [
                str(server_bin),
                "-m", str(gguf_path),
                "-t", "4", "-c", "2048", "-np", "1",
                "--host", "127.0.0.1", "--port", str(port),
            ],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    try:
        sys.path.insert(0, str(code_root))
        from llm_client import health

        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            ok, _ = health(f"http://127.0.0.1:{port}", timeout=2.0)
            if ok:
                break
            time.sleep(1.0)
        else:
            raise RuntimeError(f"Host llama-server failed to start on port {port}")

        run_stream(
            f"PYTHONPATH={code_root} python3 {e0_script} "
            f"--data {benchmark} --run --port {port} --warmup 3 "
            f"--model-tag {model_tag} --out {out_dir}"
        )
        return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def write_checksums(artifact_dir: Path, filenames: List[str]) -> Dict[str, Dict]:
    records: Dict[str, Dict] = {}
    lines: List[str] = []
    for name in filenames:
        p = artifact_dir / name
        if p.is_file():
            digest = sha256_file(p)
            size_mb = round(p.stat().st_size / (1024 * 1024), 2)
            records[name] = {"sha256": digest, "size_mb": size_mb}
            lines.append(f"{digest}  {name}")
    if lines:
        (artifact_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records


def run_stage_text(
    *,
    code_root: Path,
    work_root: Path,
    artifact_dir: Path,
    llama_dir: Path,
    base_model: str,
    epochs: int,
    skip_host_c07: bool,
) -> Dict:
    gpu_name, vram_gb, dtype = detect_gpu_profile()
    data_dir = work_root / "b03_data"
    builder = code_root / "scripts" / "build_b03_text_data.py"
    run_stream(f"python3 {builder} --out-dir {data_dir}")

    bs = 8 if vram_gb >= 20.0 else 4
    ga = 2 if bs == 8 else 4
    sft_out = work_root / "router_1_5b_lora"
    t0 = time.perf_counter()
    sft_cmd = build_text_sft_command(
        base_model=base_model,
        train_jsonl=data_dir / "train_b03_text.jsonl",
        val_jsonl=data_dir / "val_b03_text.jsonl",
        output_dir=sft_out,
        dtype=dtype,
        epochs=epochs,
        batch_size=bs,
        grad_accum=ga,
    )
    run_stream(sft_cmd)
    train_sec = round(time.perf_counter() - t0, 1)

    ckpts = sorted(glob.glob(str(sft_out / "v*" / "checkpoint-*")), key=os.path.getmtime)
    if not ckpts:
        raise RuntimeError(f"No LoRA checkpoint produced under {sft_out}")
    best_ckpt = ckpts[-1]
    merged_dir = work_root / "pocketgui_router_1_5b_merged"
    run_stream(
        f"rm -rf {merged_dir} && USE_HF=1 swift export "
        f"--use_hf true --model {base_model} --adapters {best_ckpt} "
        f"--merge_lora true --output_dir {merged_dir}"
    )

    conv_py, quant_bin, server_bin = ensure_llama_cpp(llama_dir, build_server=not skip_host_c07)
    f16_gguf = work_root / "pocketgui-router-1.5b-f16.gguf"
    q4km_gguf = work_root / "pocketgui-router-1.5b-q4_k_m.gguf"
    q4_0_gguf = work_root / "pocketgui-router-1.5b-q4_0.gguf"

    run_stream(f"python3 {conv_py} {merged_dir} --outtype f16 --outfile {f16_gguf}")
    run_stream(f"{quant_bin} {f16_gguf} {q4km_gguf} Q4_K_M")
    run_stream(f"{quant_bin} {f16_gguf} {q4_0_gguf} Q4_0")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    for src in (q4km_gguf, q4_0_gguf):
        shutil.copy2(src, artifact_dir / src.name)
    shutil.copy2(data_dir / "manifest.json", artifact_dir / "b03_text_data_manifest.json")

    c07_summary = None
    if not skip_host_c07 and server_bin is not None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        c07_out = artifact_dir / f"c07_host_precheck_{ts}"
        c07_summary = run_host_c07_precheck(
            server_bin, q4km_gguf, code_root, c07_out, "pocketgui-router-1.5b-q4_k_m",
        )

    return {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": dtype,
        "base_model": base_model,
        "epochs": epochs,
        "train_wall_sec": train_sec,
        "lora_checkpoint": best_ckpt,
        "host_c07_precheck": c07_summary.get("overall") if isinstance(c07_summary, dict) else None,
        "exported": ["pocketgui-router-1.5b-q4_k_m.gguf", "pocketgui-router-1.5b-q4_0.gguf"],
    }


def run_stage_vision(
    *,
    drive_root: Path,
    work_root: Path,
    artifact_dir: Path,
    llama_dir: Path,
    vision_model_dir: str,
) -> Dict:
    merged_vlm = resolve_vision_merged_dir(vision_model_dir, drive_root, work_root)
    conv_py, quant_bin, _ = ensure_llama_cpp(llama_dir, build_server=False)

    f16_vlm = work_root / "pocketgui-3b-f16.gguf"
    q4_0_vlm = work_root / "pocketgui-3b-q4_0.gguf"
    mmproj_f16 = work_root / "mmproj-f16.gguf"
    mmproj_q8 = work_root / "mmproj-q8_0.gguf"

    t0 = time.perf_counter()
    run_stream(f"python3 {conv_py} {merged_vlm} --outtype f16 --outfile {f16_vlm}")
    run_stream(f"{quant_bin} {f16_vlm} {q4_0_vlm} Q4_0")

    exported = ["pocketgui-3b-q4_0.gguf"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(q4_0_vlm, artifact_dir / q4_0_vlm.name)

    if not (artifact_dir / "mmproj-q8_0.gguf").is_file():
        run_stream(f"python3 {conv_py} {merged_vlm} --mmproj --outtype f16 --outfile {mmproj_f16}")
        run_stream(f"{quant_bin} {mmproj_f16} {mmproj_q8} Q8_0")
        shutil.copy2(mmproj_q8, artifact_dir / mmproj_q8.name)
        exported.append("mmproj-q8_0.gguf")
    if (mmproj_f16).is_file() and not (artifact_dir / "mmproj-f16.gguf").is_file():
        shutil.copy2(mmproj_f16, artifact_dir / mmproj_f16.name)
        exported.append("mmproj-f16.gguf")

    return {
        "source_merged_dir": str(merged_vlm),
        "export_wall_sec": round(time.perf_counter() - t0, 1),
        "exported": exported,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("all", "text", "vision"), default="all")
    ap.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE_ROOT))
    ap.add_argument("--code-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    ap.add_argument("--llama-dir", type=Path, default=Path(DEFAULT_LLAMA_DIR))
    ap.add_argument("--artifact-dir", type=Path, default=None, help="Defaults to <drive-root>/b03_artifacts")
    ap.add_argument("--base-text-model", default=BASE_TEXT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--vision-model-dir", default="", help="Optional explicit merged 3B VLM directory")
    ap.add_argument("--skip-host-c07", action="store_true", help="Skip Colab host C07 precheck after text export")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands/paths without GPU execution")
    args = ap.parse_args()

    code_root = args.code_root if (args.code_root / "eval").is_dir() else args.drive_root
    artifact_dir = args.artifact_dir or (args.drive_root / "b03_artifacts")

    if args.dry_run:
        plan = {
            "stage": args.stage,
            "code_root": str(code_root),
            "work_root": str(args.work_root),
            "artifact_dir": str(artifact_dir),
            "use_hf": os.environ.get("USE_HF"),
            "hf_transfer": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"),
            "sample_text_sft_cmd": build_text_sft_command(
                base_model=args.base_text_model,
                train_jsonl=args.work_root / "b03_data" / "train_b03_text.jsonl",
                val_jsonl=args.work_root / "b03_data" / "val_b03_text.jsonl",
                output_dir=args.work_root / "router_1_5b_lora",
                epochs=args.epochs,
            ),
            "expected_artifacts": [
                "pocketgui-router-1.5b-q4_k_m.gguf",
                "pocketgui-router-1.5b-q4_0.gguf",
                "pocketgui-3b-q4_0.gguf",
                "mmproj-q8_0.gguf",
                "SHA256SUMS.txt",
            ],
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    args.work_root.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    meta: Dict = {"task": "B03", "stage": args.stage, "started_at": datetime.now().isoformat()}

    if args.stage in ("all", "text"):
        meta["b03_text"] = run_stage_text(
            code_root=code_root,
            work_root=args.work_root,
            artifact_dir=artifact_dir,
            llama_dir=args.llama_dir,
            base_model=args.base_text_model,
            epochs=args.epochs,
            skip_host_c07=args.skip_host_c07,
        )
    if args.stage in ("all", "vision"):
        meta["b03_vision"] = run_stage_vision(
            drive_root=args.drive_root,
            work_root=args.work_root,
            artifact_dir=artifact_dir,
            llama_dir=args.llama_dir,
            vision_model_dir=args.vision_model_dir,
        )

    meta["artifacts"] = write_checksums(
        artifact_dir,
        [
            "pocketgui-router-1.5b-q4_k_m.gguf",
            "pocketgui-router-1.5b-q4_0.gguf",
            "pocketgui-3b-q4_0.gguf",
            "mmproj-q8_0.gguf",
            "mmproj-f16.gguf",
        ],
    )
    meta["finished_at"] = datetime.now().isoformat()
    (artifact_dir / "b03_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== B03 ({args.stage}) 完成！产物目录: {artifact_dir} ===", flush=True)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
