#!/usr/bin/env python3
"""C06: Reproducible multi-run system task benchmark with independent ADB oracles.

Runs from a fixed initial state (Home screen) and verifies each task independently:
  - version:  `demo_auto_tap.py --goal 查看系统版本 --execute` vs `getprop ro.build.version.release`
  - dark_off: `--instruction 关闭深色模式 --execute` vs `cmd uimode night` == `Night mode: no`
  - dark_on:  `--instruction 打开深色模式 --execute` vs `cmd uimode night` == `Night mode: yes`

Usage:
    python -X utf8 eval/bench_c06_tasks.py --runs 10 --out eval_logs/c06_report.json
"""

import argparse
import json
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
    p = subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / "demo_auto_tap.py"), *args_list],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    try:
        data = json.loads((p.stdout or "").strip())
    except Exception:
        data = {"status": "parse_error", "raw": (p.stdout or "")[-200:], "rc": p.returncode}
    return data, ms


def _summarize(rows):
    ok = sum(1 for r in rows if r["oracle_ok"] and r["status"] == "ok")
    wrong_done = sum(1 for r in rows if r["status"] == "ok" and not r["oracle_ok"])
    times = sorted(r["ms"] for r in rows)
    return {
        "n": len(rows),
        "success": ok,
        "success_rate": round(ok / max(1, len(rows)), 4),
        "wrong_completions": wrong_done,
        "p50_ms": round(statistics.median(times), 1) if times else None,
        "p90_ms": round(times[min(len(times) - 1, int(len(times) * 0.9))], 1) if times else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="Runs per task group")
    ap.add_argument("--out", default=str(ROOT / "eval_logs" / "c06_report.json"))
    ap.add_argument("--only", choices=["all", "version", "dark"], default="all")
    args = ap.parse_args()

    android_rel = _shell("getprop ro.build.version.release")
    miui_inc = _shell("getprop ro.build.version.incremental")
    orig_night = _shell("cmd uimode night")

    results = {"android_release": android_rel, "incremental": miui_inc, "orig_night": orig_night, "tasks": {}}

    if args.only in ("all", "version"):
        ver_rows = []
        for i in range(1, args.runs + 1):
            _reset_to_home()
            adb("shell", "am", "force-stop", "com.android.settings", timeout=5)
            time.sleep(0.4)
            data, ms = _run_demo(["--goal", "查看系统版本", "--execute", "--nav-retries", "2"])
            val = str(data.get("value", "") or "")
            oracle_ok = bool(val) and (miui_inc in val or android_rel in val or "OS" in val)
            act_val = data.get("actions", 0)
            row = {"run": i, "status": data.get("status"), "actions": len(act_val) if isinstance(act_val, list) else int(act_val or 0),
                   "value": val, "oracle_ok": oracle_ok, "ms": ms}
            ver_rows.append(row)
            print(f"[version {i}/{args.runs}] status={row['status']} oracle={oracle_ok} actions={row['actions']} ms={ms} val={val!r}")
        results["tasks"]["version"] = {"summary": _summarize(ver_rows), "rows": ver_rows}

    if args.only in ("all", "dark"):
        dark_rows = []
        for i in range(1, args.runs + 1):
            target_off = (i % 2 == 1)
            want_str = "Night mode: no" if target_off else "Night mode: yes"
            inst = "关闭深色模式" if target_off else "打开深色模式"
            # Force opposite initial state before each run
            _shell(f"cmd uimode night {'yes' if target_off else 'no'}")
            adb("shell", "am", "force-stop", "com.android.settings", timeout=5)
            _reset_to_home()
            data, ms = _run_demo(["--instruction", inst, "--execute", "--nav-retries", "2"])
            actual = _shell("cmd uimode night")
            oracle_ok = (actual == want_str)
            act_val = data.get("actions", 0)
            row = {"run": i, "inst": inst, "status": data.get("status"), "actions": len(act_val) if isinstance(act_val, list) else int(act_val or 0),
                   "actual": actual, "oracle_ok": oracle_ok, "ms": ms}
            dark_rows.append(row)
            print(f"[dark {i}/{args.runs}] {inst} status={row['status']} oracle={oracle_ok} actual={actual!r} ms={ms}")
        results["tasks"]["dark_mode"] = {"summary": _summarize(dark_rows), "rows": dark_rows}
        # Restore original night mode cleanly
        if "yes" in orig_night:
            _shell("cmd uimode night yes")
        elif "no" in orig_night:
            _shell("cmd uimode night no")

    _reset_to_home()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("C06 SUMMARY:", json.dumps({k: v["summary"] for k, v in results["tasks"].items()}, ensure_ascii=False))
    print(f"Report written to {out_p}")


if __name__ == "__main__":
    main()
