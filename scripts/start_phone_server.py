#!/usr/bin/env python3
"""
Start persistent llama-server on Android phone (bound strictly to 127.0.0.1)
and forward port over USB via `adb forward`.

Usage:
  python scripts/start_phone_server.py --backend cpu --mmproj mmproj-f16.gguf
  python scripts/start_phone_server.py --backend vulkan --mmproj mmproj-q8_0.gguf -ngl 99
  python scripts/start_phone_server.py --stop
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import health  # noqa: E402

REMOTE_DIR = "/data/local/tmp/pocketgui"


def find_adb() -> str:
    local = ROOT / "adb.exe"
    if local.exists():
        return str(local)
    found = shutil.which("adb") or shutil.which("adb.exe")
    if found:
        return found
    raise FileNotFoundError("adb.exe not found in repo root or PATH.")


def adb_run(adb: str, *args: str, check: bool = True) -> str:
    res = subprocess.run([adb, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and res.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)} failed:\n{res.stderr.strip()}")
    return (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()


def get_server_pid(adb: str) -> Optional[str]:
    out = adb_run(adb, "shell", "pidof", "llama-server", check=False).strip()
    return out.split()[0] if out else None


def get_rss_mb(adb: str, pid: str) -> Optional[float]:
    out = adb_run(adb, "shell", f"grep VmRSS /proc/{pid}/status", check=False)
    for tok in out.split():
        if tok.isdigit():
            return round(int(tok) / 1024.0, 1)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Start/stop persistent llama-server on Android via ADB")
    p.add_argument("--remote-dir", default=REMOTE_DIR)
    p.add_argument("--bin-subdir", default=".", help="Subdirectory under remote-dir containing llama-server (e.g. bin_cpu or bin_vulkan)")
    p.add_argument("--model", default="pocketgui-3b-q4_k_m.gguf")
    p.add_argument("--mmproj", default="mmproj-f16.gguf")
    p.add_argument("--backend", choices=["cpu", "vulkan"], default="cpu")
    p.add_argument("-t", "--threads", type=int, default=4)
    p.add_argument("-c", "--ctx-size", type=int, default=4096)
    p.add_argument("-ngl", "--n-gpu-layers", type=int, default=99, help="Used when --backend vulkan")
    p.add_argument("--image-max-tokens", type=int, default=384)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--wait-sec", type=int, default=90)
    p.add_argument("--stop", action="store_true", help="Stop running llama-server on phone and exit")
    args = p.parse_args()

    adb = find_adb()
    devs = adb_run(adb, "devices")
    if "\tdevice" not in devs:
        raise SystemExit(f"No authorized Android device found:\n{devs}")

    if args.stop:
        adb_run(adb, "shell", "pkill -f llama-server || true", check=False)
        adb_run(adb, "forward", "--remove", f"tcp:{args.port}", check=False)
        print("Stopped llama-server and removed adb forward.")
        return

    # Kill any previous instance cleanly
    adb_run(adb, "shell", "pkill -f llama-server || true", check=False)
    time.sleep(0.5)

    bin_dir = f"{args.remote_dir}/{args.bin_subdir}".rstrip("/.")
    server_bin = f"{bin_dir}/llama-server"
    log_file = f"{args.remote_dir}/llama_server.log"

    # Check binary exists and print version
    ver = adb_run(adb, "shell", f"LD_LIBRARY_PATH={bin_dir} {server_bin} --version", check=False)
    print(f"Remote llama-server --version:\n{ver}\n")

    offload_flags = (
        f"-ngl {args.n_gpu_layers}"
        if args.backend == "vulkan"
        else "-ngl 0 --no-mmproj-offload"
    )

    launch_cmd = (
        f"cd {args.remote_dir} && "
        f"nohup env LD_LIBRARY_PATH={bin_dir} {server_bin} "
        f"-m {args.model} "
        f"--mmproj {args.mmproj} "
        f"{offload_flags} "
        f"--image-max-tokens {args.image_max_tokens} "
        f"-t {args.threads} -c {args.ctx_size} "
        f"--host 127.0.0.1 --port {args.port} "
        f"> {log_file} 2>&1 < /dev/null &"
    )
    print(f"Launching llama-server ({args.backend}) on phone...")
    t0 = time.perf_counter()
    adb_run(adb, "shell", launch_cmd)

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
                f"READY in {load_sec:.2f}s | URL={base_url} | "
                f"PID={pid} | RSS={rss} MB | health={msg.strip()}"
            )
            return
        time.sleep(1.0)

    tail = adb_run(adb, "shell", f"tail -n 30 {log_file}", check=False)
    raise SystemExit(f"llama-server failed to become ready within {args.wait_sec}s.\nLog tail:\n{tail}")


if __name__ == "__main__":
    main()
