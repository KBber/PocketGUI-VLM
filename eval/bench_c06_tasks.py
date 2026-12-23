#!/usr/bin/env python3
"""C06: Reproducible multi-run system task benchmark with independent ADB oracles.

Runs from a fixed initial state (Home screen) and verifies each task independently:
  - version:  `demo_auto_tap.py --goal 查看系统版本 --execute` vs the corresponding release or incremental property
  - dark_off: `--instruction 关闭深色模式 --execute` vs `cmd uimode night` == `Night mode: no`
  - dark_on:  `--instruction 打开深色模式 --execute` vs `cmd uimode night` == `Night mode: yes`

Usage:
    python -X utf8 eval/bench_c06_tasks.py --runs 10 --out eval_logs/c06_report.json

The separate bench_c06_writes.py entry point handles notes and supervised favorites.
P50 is the median. P90 uses nearest rank. Both include failed task attempts and
exclude setup, independent verification and cleanup.
"""

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui_tree import adb  # noqa: E402


def _shell(cmd: str) -> str:
    return adb("shell", *cmd.split(), timeout=8).decode("utf-8", "replace").strip()


def _reset_to_home() -> None:
    adb("shell", "input", "keyevent", "3", timeout=5)
    time.sleep(0.8)


def _run_demo(args_list, timeout: int = 90):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "demo_auto_tap.py"), *args_list],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        data = json.loads(p.stdout)
        if not isinstance(data, dict) or (p.returncode and data.get("status") == "ok"):
            data = {"status": "process_error"}
    except subprocess.TimeoutExpired:
        data = {"status": "timeout"}
    except json.JSONDecodeError:
        data = {"status": "parse_error"}
    return data, round((time.perf_counter() - t0) * 1000.0, 1)


def version_matches(value: str, release: str, incremental: str) -> bool:
    """Bind each named UI field to its own property, never a substring."""
    value = value.strip()
    android = re.fullmatch(r"Android\s*(?:版本|version)[：:\s]+(?:Android\s+)?(\d+(?:\.\d+)*)",
                           value, re.IGNORECASE)
    if android:
        return android[1] == release.strip()
    os_field = re.fullmatch(r"(?:系统版本|MIUI\s*版本|OS\s*(?:版本|version))[：:\s]+(\S+)",
                            value, re.IGNORECASE)
    if not os_field:
        return False
    build = re.sub(r"^OS(?=\d)", "", incremental.strip())
    shown = re.sub(r"^OS(?=\d)", "", os_field[1])
    if not re.fullmatch(r"\d+(?:[._-][A-Za-z0-9]+)+", build):
        return False
    # Xiaomi displays an extra channel suffix, e.g. WMCCNXM.C11.
    return shown == build or bool(
        re.search(r"\.[A-Z]+XM$", build) and re.fullmatch(re.escape(build) + r"\.C\d+", shown)
    )


def _set_night(mode: str) -> None:
    _shell(f"cmd uimode night {mode}")
    if _shell("cmd uimode night") != f"Night mode: {mode}":
        raise RuntimeError(f"Could not verify night mode {mode}")


def _summarize(rows):
    ok = sum(1 for r in rows if r["oracle_ok"] and r["status"] == "ok")
    wrong_done = sum(1 for r in rows if r["status"] == "ok" and r["oracle_ok"] is False)
    times = sorted(r["ms"] for r in rows)
    return {
        "n": len(rows),
        "success": ok,
        "success_rate": round(ok / max(1, len(rows)), 4),
        "wrong_completions": wrong_done,
        "p50_ms": round(statistics.median(times), 1) if times else None,
        "p90_ms": round(times[math.ceil(len(times) * 0.9) - 1], 1) if times else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="Runs per task group")
    ap.add_argument("--out", default=str(ROOT / "eval_logs" / "c06_report.json"))
    ap.add_argument("--only", choices=["all", "version", "dark"], default="all")
    args = ap.parse_args()

    if args.runs < 1:
        ap.error("--runs must be positive")
    android_rel = _shell("getprop ro.build.version.release")
    miui_inc = _shell("getprop ro.build.version.incremental")
    orig_night = _shell("cmd uimode night")
    initial = re.fullmatch(r"Night mode: (yes|no|auto)", orig_night)
    if args.only in ("all", "dark") and not initial:
        ap.error("Unrecognized night mode, cannot guarantee restoration")

    results = {"android_release": android_rel, "incremental": miui_inc, "orig_night": orig_night, "tasks": {}}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_p)

    def record(task, i, data, ms, oracle_ok, **details):
        actions = data.get("actions", 0)
        row = {"run": i, "status": data.get("status"), "ms": ms, "oracle_ok": oracle_ok,
               "actions": len(actions) if isinstance(actions, list) else int(actions or 0), **details}
        group = results["tasks"].setdefault(task, {"rows": []})
        group["rows"].append(row)
        group["summary"] = _summarize(group["rows"])
        checkpoint()
        print(f"[{task} {i}/{args.runs}] {row}", flush=True)

    if args.only in ("all", "version"):
        for i in range(1, args.runs + 1):
            _reset_to_home()
            adb("shell", "am", "force-stop", "com.android.settings", timeout=5)
            time.sleep(0.4)
            data, ms = _run_demo(["--goal", "查看系统版本", "--execute", "--nav-retries", "2"])
            val = str(data.get("value") or "")
            record("version", i, data, ms, version_matches(val, android_rel, miui_inc), value=val)

    if args.only in ("all", "dark"):
        try:
            for i in range(1, args.runs + 1):
                target_off = i % 2 == 1
                inst = "关闭深色模式" if target_off else "打开深色模式"
                _set_night("yes" if target_off else "no")
                adb("shell", "am", "force-stop", "com.android.settings", timeout=5)
                _reset_to_home()
                data, ms = _run_demo(["--instruction", inst, "--execute", "--nav-retries", "2"])
                actual = _shell("cmd uimode night")
                expected = "Night mode: no" if target_off else "Night mode: yes"
                record("dark_mode", i, data, ms, actual == expected, inst=inst, actual=actual)
        finally:
            _set_night(initial[1])
            results["night_restored"] = True
            checkpoint()

    _reset_to_home()
    print("C06 SUMMARY:", json.dumps({k: v["summary"] for k, v in results["tasks"].items()}, ensure_ascii=False))
    print(f"Report written to {out_p}")


if __name__ == "__main__":
    main()
