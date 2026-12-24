#!/usr/bin/env python3
"""
Start persistent llama-server on Android phone (bound strictly to 127.0.0.1)
and forward port over USB via `adb forward`.

Supports:
  - `--backend {cpu,opencl,vulkan}` (automatically appends `/vendor/lib64` for Adreno OpenCL)
  - `--no-mmproj` pure-text router mode (for `pocketgui-router-1.5b-*.gguf` / `qwen2.5-1.5b-*.gguf`)
  - `-np / --parallel 1` single-slot KV cache memory saving
  - Non-hanging detached remote script startup on Windows PowerShell

Usage:
  # Vision CPU baseline:
  python scripts/start_phone_server.py --backend cpu --model pocketgui-3b-q4_k_m.gguf --mmproj mmproj-f16.gguf
  # Vision Adreno 740 OpenCL (Q4_0 fast kernels):
  python scripts/start_phone_server.py --backend opencl --model pocketgui-3b-q4_0.gguf --mmproj mmproj-q8_0.gguf -ngl 99
  # Pure-text 1.5B router (no mmproj):
  python scripts/start_phone_server.py --backend cpu --model pocketgui-router-1.5b-q4_k_m.gguf --no-mmproj
  # Stop running server:
  python scripts/start_phone_server.py --stop
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import health  # noqa: E402

REMOTE_DIR = "/data/local/tmp/pocketgui"
DEFAULT_SUBDIRS = {
    "cpu": "bin_cpu",
    "opencl": "bin_opencl",
    "vulkan": "bin_vulkan",
}


def find_adb() -> str:
    local = ROOT / "adb.exe"
    if local.exists():
        return str(local)
    found = shutil.which("adb") or shutil.which("adb.exe")
    if found:
        return found
    raise FileNotFoundError("adb.exe not found in repo root or PATH.")


def adb_run(adb: str, *args: str, check: bool = True, timeout: int = 20) -> str:
    res = subprocess.run(
        [adb, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)} failed:\n{res.stderr.strip()}")
    return (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()


def resolve_bin_dir(remote_dir: str, backend: str, bin_subdir: str) -> str:
    base = remote_dir.rstrip("/")
    sub = bin_subdir.strip()
    if sub == "auto":
        sub = DEFAULT_SUBDIRS[backend]
    if sub in ("", "."):
        return base
    return f"{base}/{sub.strip('/')}"


def build_ld_library_path(bin_dir: str, backend: str) -> str:
    if backend in ("opencl", "vulkan"):
        return f"{bin_dir}:/vendor/lib64:/system/vendor/lib64"
    return bin_dir


def use_mmproj(mmproj: str, no_mmproj: bool) -> bool:
    return not no_mmproj and bool(mmproj and mmproj.strip().lower() not in ("", "none", "null"))


def build_server_script(
    *,
    remote_dir: str,
    bin_dir: str,
    backend: str,
    model: str,
    mmproj: str = "mmproj-f16.gguf",
    no_mmproj: bool = False,
    no_mmproj_offload: bool = False,
    threads: int = 4,
    ctx_size: int = 2048,
    parallel: int = 1,
    n_gpu_layers: int = 99,
    image_max_tokens: int = 384,
    port: int = 8080,
) -> str:
    """Build a POSIX shell script launching `llama-server` cleanly detached from ADB pipes."""
    server_bin = f"{bin_dir}/llama-server"
    log_file = f"{remote_dir.rstrip('/')}/llama_server.log"
    ld_path = build_ld_library_path(bin_dir, backend)
    has_mm = use_mmproj(mmproj, no_mmproj)

    flags = [f"-m {model}"]
    if has_mm:
        flags.append(f"--mmproj {mmproj}")
    if backend in ("opencl", "vulkan"):
        flags.append(f"-ngl {n_gpu_layers}")
        if has_mm and no_mmproj_offload:
            flags.append("--no-mmproj-offload")
    else:
        flags.append("-ngl 0")
        if has_mm:
            flags.append("--no-mmproj-offload")
    if has_mm:
        flags.append(f"--image-max-tokens {image_max_tokens}")
    flags.extend([
        f"-t {threads}",
        f"-c {ctx_size}",
        f"-np {parallel}",
        f"--host 127.0.0.1 --port {port}",
    ])
    joined = " ".join(flags)
    return (
        "#!/system/bin/sh\n"
        f"cd {remote_dir.rstrip('/')} || exit 1\n"
        f"export LD_LIBRARY_PATH={ld_path}\n"
        f"nohup {server_bin} {joined} > {log_file} 2>&1 < /dev/null &\n"
    )


def get_server_pid(adb: str) -> Optional[str]:
    out = adb_run(adb, "shell", "pidof", "llama-server", check=False).strip()
    return out.split()[0] if out else None


def get_rss_mb(adb: str, pid: str) -> Optional[float]:
    out = adb_run(adb, "shell", f"grep VmRSS /proc/{pid}/status", check=False)
    for tok in out.split():
        if tok.isdigit():
            return round(int(tok) / 1024.0, 1)
    return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Start/stop persistent llama-server on Android via ADB")
    p.add_argument("--remote-dir", default=REMOTE_DIR)
    p.add_argument(
        "--bin-subdir",
        default="auto",
        help="Subdirectory under remote-dir ('auto' -> bin_cpu/bin_opencl/bin_vulkan, or '.' / custom)",
    )
    p.add_argument("--model", default="pocketgui-3b-q4_k_m.gguf")
    p.add_argument("--mmproj", default="mmproj-f16.gguf", help="Projector GGUF (ignored when --no-mmproj is set)")
    p.add_argument("--no-mmproj", action="store_true", help="Pure-text router mode without multimodal projector")
    p.add_argument("--no-mmproj-offload", action="store_true", help="Keep mmproj ViT on CPU while offloading LLM to OpenCL/Vulkan")
    p.add_argument("--backend", choices=["cpu", "opencl", "vulkan"], default="cpu")
    p.add_argument("-t", "--threads", type=int, default=4)
    p.add_argument("-c", "--ctx-size", type=int, default=2048)
    p.add_argument("-np", "--parallel", type=int, default=1, help="Parallel slots (1 minimizes phone VmRSS)")
    p.add_argument("-ngl", "--n-gpu-layers", type=int, default=99, help="Used when --backend opencl/vulkan")
    p.add_argument("--image-max-tokens", type=int, default=384)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--wait-sec", type=int, default=120)
    p.add_argument("--stop", action="store_true", help="Stop running llama-server on phone and exit")
    p.add_argument("--print-script", action="store_true", help="Print generated remote launch script and exit")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    bin_dir = resolve_bin_dir(args.remote_dir, args.backend, args.bin_subdir)
    script_text = build_server_script(
        remote_dir=args.remote_dir,
        bin_dir=bin_dir,
        backend=args.backend,
        model=args.model,
        mmproj=args.mmproj,
        no_mmproj=args.no_mmproj,
        no_mmproj_offload=args.no_mmproj_offload,
        threads=args.threads,
        ctx_size=args.ctx_size,
        parallel=args.parallel,
        n_gpu_layers=args.n_gpu_layers,
        image_max_tokens=args.image_max_tokens,
        port=args.port,
    )
    if args.print_script:
        print(script_text, end="")
        return 0

    adb = find_adb()
    devs = adb_run(adb, "devices")
    if "\tdevice" not in devs:
        raise SystemExit(f"No authorized Android device found:\n{devs}")

    if args.stop:
        adb_run(adb, "shell", "pkill -f llama-server || true", check=False)
        adb_run(adb, "forward", "--remove", f"tcp:{args.port}", check=False)
        print("Stopped llama-server and removed adb forward.")
        return 0

    # Fallback to remote_dir root if `auto` bin_cpu doesn't exist on older phone setups
    if args.bin_subdir == "auto":
        chk = adb_run(adb, "shell", f"test -x {bin_dir}/llama-server && echo ok", check=False)
        if "ok" not in chk and args.backend == "cpu":
            bin_dir = args.remote_dir.rstrip("/")
            script_text = build_server_script(
                remote_dir=args.remote_dir,
                bin_dir=bin_dir,
                backend=args.backend,
                model=args.model,
                mmproj=args.mmproj,
                no_mmproj=args.no_mmproj,
                threads=args.threads,
                ctx_size=args.ctx_size,
                parallel=args.parallel,
                n_gpu_layers=args.n_gpu_layers,
                image_max_tokens=args.image_max_tokens,
                port=args.port,
            )

    adb_run(adb, "shell", "pkill -f llama-server || true", check=False)
    time.sleep(0.5)

    server_bin = f"{bin_dir}/llama-server"
    ld_path = build_ld_library_path(bin_dir, args.backend)
    log_file = f"{args.remote_dir.rstrip('/')}/llama_server.log"
    remote_sh = f"{args.remote_dir.rstrip('/')}/launch_server.sh"

    ver = adb_run(adb, "shell", f"LD_LIBRARY_PATH={ld_path} {server_bin} --version", check=False)
    print(f"Remote llama-server --version:\n{ver}\n")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", suffix=".sh", delete=False) as tf:
        tf.write(script_text)
        local_sh = tf.name
    try:
        adb_run(adb, "push", local_sh, remote_sh)
    finally:
        if os.path.exists(local_sh):
            os.remove(local_sh)

    mode_desc = "pure-text" if not use_mmproj(args.mmproj, args.no_mmproj) else f"vision ({args.mmproj})"
    print(f"Launching llama-server ({args.backend}, {mode_desc}) on phone...")
    t0 = time.perf_counter()

    # Detached Popen with DEVNULL prevents Windows adb.exe from blocking on inherited background fds.
    launcher = subprocess.Popen(
        [adb, "shell", "sh", remote_sh],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        launcher.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass

    adb_run(adb, "forward", f"tcp:{args.port}", f"tcp:{args.port}")
    base_url = f"http://127.0.0.1:{args.port}"

    deadline = time.perf_counter() + args.wait_sec
    while time.perf_counter() < deadline:
        ok, msg = health(base_url, timeout=2.0)
        if ok:
            load_sec = time.perf_counter() - t0
            pid = get_server_pid(adb)
            rss = get_rss_mb(adb, pid) if pid else None
            print(
                f"READY in {load_sec:.2f}s | URL={base_url} | backend={args.backend} | "
                f"PID={pid} | RSS={rss} MB | health={msg.strip()}"
            )
            return 0
        time.sleep(1.0)

    tail = adb_run(adb, "shell", f"tail -n 30 {log_file}", check=False)
    raise SystemExit(f"llama-server failed to become ready within {args.wait_sec}s.\nLog tail:\n{tail}")


if __name__ == "__main__":
    raise SystemExit(main())
