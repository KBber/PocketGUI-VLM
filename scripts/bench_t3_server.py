#!/usr/bin/env python3
"""
T3 Acceptance Benchmark: 10 consecutive calls against persistent on-device llama-server.
Verifies:
  1. Server PID never changes across all steps (model loaded only once).
  2. Logs first-step vs subsequent-step wall time, timings (cache_n, prompt_ms, predicted_ms),
     process RSS (MB), and battery temperature (C) to JSONL.
"""

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import DEFAULT_BASE_URL, health, infer_gui  # noqa: E402
from scoring import parse_answer  # noqa: E402


def find_adb() -> str:
    local = ROOT / "adb.exe"
    if local.exists():
        return str(local)
    found = shutil.which("adb") or shutil.which("adb.exe")
    if found:
        return found
    raise FileNotFoundError("adb.exe not found.")


def adb_bytes(adb: str, *args: str) -> bytes:
    res = subprocess.run([adb, *args], capture_output=True, check=True)
    return res.stdout


def adb_text(adb: str, *args: str) -> str:
    res = subprocess.run([adb, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return res.stdout


def get_pid(adb: str) -> Optional[str]:
    out = adb_text(adb, "shell", "pidof", "llama-server").strip()
    return out.split()[0] if out else None


def get_rss_mb(adb: str, pid: Optional[str]) -> Optional[float]:
    if not pid:
        return None
    out = adb_text(adb, "shell", f"grep VmRSS /proc/{pid}/status")
    for tok in out.split():
        if tok.isdigit():
            return round(int(tok) / 1024.0, 1)
    return None


def get_battery_temp_c(adb: str) -> Optional[float]:
    out = adb_text(adb, "shell", "dumpsys", "battery")
    m = re.search(r"temperature:\s*(\d+)", out)
    return round(int(m.group(1)) / 10.0, 1) if m else None


def main() -> None:
    p = argparse.ArgumentParser(description="T3 10-step consecutive benchmark against on-device llama-server")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--instruction", default="设置")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--reuse-screenshot", action="store_true", help="Capture 1 screenshot and reuse across steps (tests prefix/image cache)")
    p.add_argument("--out", default="")
    args = p.parse_args()

    ok, msg = health(args.base_url)
    if not ok:
        raise SystemExit(f"llama-server not healthy at {args.base_url}: {msg}")

    adb = find_adb()
    init_pid = get_pid(adb)
    if not init_pid:
        raise SystemExit("Could not find llama-server PID on phone.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (ROOT / "logs" / f"t3_bench_{ts}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cached_png: Optional[bytes] = None
    rows = []

    print(f"Starting T3 benchmark: {args.steps} steps | PID={init_pid} | log={out_path}")
    with out_path.open("w", encoding="utf-8") as wf:
        for step in range(1, args.steps + 1):
            t_cap0 = time.perf_counter()
            if args.reuse_screenshot and cached_png is not None:
                png = cached_png
            else:
                png = adb_bytes(adb, "exec-out", "screencap", "-p")
                cached_png = png
            cap_ms = round((time.perf_counter() - t_cap0) * 1000.0, 1)

            content, timings, wall_s = infer_gui(
                png,
                args.instruction,
                max_tokens=args.max_tokens,
                cache_prompt=True,
                base_url=args.base_url,
            )
            cur_pid = get_pid(adb)
            rss_mb = get_rss_mb(adb, cur_pid)
            temp_c = get_battery_temp_c(adb)
            parsed = parse_answer(content)

            rec = {
                "step": step,
                "pid": cur_pid,
                "pid_unchanged": (cur_pid == init_pid),
                "screencap_ms": cap_ms,
                "wall_ms": round(wall_s * 1000.0, 1),
                "cache_n": timings.get("cache_n"),
                "prompt_n": timings.get("prompt_n"),
                "prompt_ms": timings.get("prompt_ms"),
                "predicted_n": timings.get("predicted_n"),
                "predicted_ms": timings.get("predicted_ms"),
                "rss_mb": rss_mb,
                "battery_temp_c": temp_c,
                "parsed": parsed,
                "raw_output": content,
            }
            rows.append(rec)
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            wf.flush()

            print(
                f"  step {step:02d}/{args.steps} | wall={rec['wall_ms']:7.1f} ms | "
                f"prompt={rec['prompt_ms']} ms (cache_n={rec['cache_n']}) | "
                f"decode={rec['predicted_ms']} ms | RSS={rss_mb} MB | temp={temp_c}C | "
                f"PID_OK={rec['pid_unchanged']} | parsed={parsed}"
            )

    all_pid_ok = all(r["pid_unchanged"] for r in rows)
    first_ms = rows[0]["wall_ms"]
    subsequent = [r["wall_ms"] for r in rows[1:]]
    med_sub = round(statistics.median(subsequent), 1) if subsequent else first_ms
    max_rss = max((r["rss_mb"] for r in rows if r["rss_mb"] is not None), default=None)

    print("\n=== T3 Summary ===")
    print(f"Steps completed : {len(rows)}/{args.steps}")
    print(f"Single load PID : {all_pid_ok} (PID={init_pid})")
    print(f"Step 1 wall_ms  : {first_ms:.1f} ms")
    print(f"Step 2..N median: {med_sub:.1f} ms")
    print(f"Peak RSS        : {max_rss} MB")
    print(f"Raw JSONL log   : {out_path}")


if __name__ == "__main__":
    main()
