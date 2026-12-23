#!/usr/bin/env python3
"""C02: time ping, dump, worker queue, and return-to-home separately.

Usage:
    python -X utf8 eval/bench_c02_probe.py --runs 20
    python -X utf8 eval/bench_c02_probe.py --runs 20 --scenes home,settings,douyin,xhs

Does not run `uiautomator dump`. Raw XML is discarded. Device serials are never written.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_bridge  # noqa: E402
import ui_tree  # noqa: E402

SCENES = {
    "home": {"kind": "home"},
    "settings": {"kind": "intent", "action": "android.settings.SETTINGS"},
    "douyin": {"kind": "pkg", "pkg": "com.ss.android.ugc.aweme"},
    "xhs": {"kind": "pkg", "pkg": "com.xingin.xhs"},
}


def _adb(*args: str, timeout: int = 20) -> str:
    return ui_tree.adb(*args, timeout=timeout).decode("utf-8", "replace")


def _pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 1)


def _summarise(rows: List[Dict], key: str) -> Dict:
    calls = [r[key] for r in rows]
    ok = [c for c in calls if c.get("ok")]
    walls = [float(c["wall_ms"]) for c in ok]
    handles = [float(c["handle_ms"]) for c in ok if c.get("handle_ms") is not None]
    queues = [float(c["queue_ms"]) for c in ok if c.get("queue_ms") is not None]
    errors = {}
    for c in calls:
        if not c.get("ok"):
            err = str(c.get("error") or "unknown")
            errors[err] = errors.get(err, 0) + 1
    return {
        "attempts": len(calls),
        "ok": len(ok),
        "failures": len(calls) - len(ok),
        "wall_ms_p50": _pct(walls, 0.5),
        "wall_ms_p90": _pct(walls, 0.9),
        "handle_ms_p50": _pct(handles, 0.5),
        "handle_ms_p90": _pct(handles, 0.9),
        "queue_ms_p50": _pct(queues, 0.5),
        "queue_ms_p90": _pct(queues, 0.9),
        "errors": errors,
        "lanes": sorted({c.get("lane") for c in ok if c.get("lane")}),
    }


def bridge_pid() -> Optional[str]:
    try:
        out = _adb("shell", "pidof", a11y_bridge.PACKAGE).strip()
    except (subprocess.SubprocessError, OSError):
        return None
    return out.split()[0] if out else None


def foreground_pkg() -> str:
    try:
        raw = _adb("shell", "dumpsys", "window", timeout=15)
    except (subprocess.SubprocessError, OSError):
        return ""
    for line in raw.splitlines():
        if "mCurrentFocus" in line or "mFocusedApp" in line:
            for token in line.replace("}", " ").replace("/", " ").split():
                if "." in token and not token.startswith("Window"):
                    return token.strip()
    return ""


def launch_package(pkg: str) -> None:
    """Start an app without `monkey`, which can hang the adb shell on HyperOS."""
    resolved = _adb("shell", "cmd", "package", "resolve-activity", "--brief", pkg, timeout=15)
    component = ""
    for line in reversed(resolved.splitlines()):
        line = line.strip()
        if "/" in line and not line.startswith("priority"):
            component = line
            break
    if not component:
        raise RuntimeError("no_launcher:" + pkg)
    _adb("shell", "am", "start", "-n", component, timeout=20)


def launch_scene(name: str) -> None:
    spec = SCENES[name]
    if spec["kind"] == "home":
        _adb("shell", "input", "keyevent", "3")
    elif spec["kind"] == "intent":
        _adb("shell", "am", "start", "-a", spec["action"])
    else:
        launch_package(spec["pkg"])
    time.sleep(2.0)


def recover_home(timeout_s: float = 15.0) -> Dict:
    t0 = time.perf_counter()
    _adb("shell", "input", "keyevent", "3")
    deadline = t0 + timeout_s
    last = None
    while time.perf_counter() < deadline:
        last = a11y_bridge.timed_call("ping", timeout=2.0)
        if last.get("ok"):
            return {
                "ok": True,
                "recover_ms": round((time.perf_counter() - t0) * 1000, 1),
                "ping": last,
                "pid": bridge_pid(),
            }
        time.sleep(0.2)
    return {
        "ok": False,
        "recover_ms": round((time.perf_counter() - t0) * 1000, 1),
        "ping": last,
        "pid": bridge_pid(),
    }


def run_scene(name: str, runs: int) -> Dict:
    launch_error = None
    try:
        launch_scene(name)
    except (subprocess.SubprocessError, OSError, RuntimeError) as e:
        launch_error = type(e).__name__
    pkg = foreground_pkg()
    a11y_bridge.thaw()
    time.sleep(0.2)
    rows = []
    pid_before = bridge_pid()
    aborted = None
    for _ in range(runs):
        row = a11y_bridge.probe_once()
        rows.append(row)
        if not row["ping"]["ok"]:
            aborted = row["ping"].get("error") or "ping_failed"
            break
        time.sleep(0.15)
    try:
        recovery = recover_home()
    except (subprocess.SubprocessError, OSError) as e:
        recovery = {"ok": False, "recover_ms": None, "error": type(e).__name__, "pid": bridge_pid()}
    return {
        "launch_error": launch_error,
        "scene": name,
        "foreground_pkg": pkg,
        "pid_before": pid_before,
        "pid_after": bridge_pid(),
        "ping": _summarise(rows, "ping"),
        "dump": _summarise(rows, "dump"),
        "recover_home": recovery,
        "aborted": aborted,
        "samples": [
            {
                "ping_ok": r["ping"]["ok"],
                "ping_wall_ms": r["ping"]["wall_ms"],
                "ping_handle_ms": r["ping"]["handle_ms"],
                "ping_queue_ms": r["ping"]["queue_ms"],
                "ping_error": r["ping"]["error"],
                "dump_ok": r["dump"]["ok"],
                "dump_wall_ms": r["dump"]["wall_ms"],
                "dump_handle_ms": r["dump"]["handle_ms"],
                "dump_queue_ms": r["dump"]["queue_ms"],
                "dump_nodes": r["dump"]["nodes"],
                "dump_error": r["dump"]["error"],
            }
            for r in rows
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="C02 ping/dump/recover probe")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--scenes", default="home,settings,douyin,xhs")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    names = [s.strip() for s in args.scenes.split(",") if s.strip()]
    unknown = [s for s in names if s not in SCENES]
    if unknown:
        raise SystemExit("unknown scenes: " + ",".join(unknown))

    status = a11y_bridge.status()
    report = {
        "runs": args.runs,
        "status": {k: status.get(k) for k in ("installed", "enabled", "connected", "api")},
        "pid": bridge_pid(),
        "scenes": [],
    }
    if not status.get("connected"):
        report["error"] = "bridge_not_connected"
        text = json.dumps(report, ensure_ascii=False, indent=2)
        print(text)
        return 1

    out_p = Path(args.out) if args.out else None

    def _flush() -> str:
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if out_p:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text + "\n", encoding="utf-8")
        return text

    for name in names:
        scene = run_scene(name, args.runs)
        report["scenes"].append(scene)
        _flush()
        if scene["ping"]["failures"] or scene.get("aborted"):
            report["aborted_after"] = name
            break

    # Leave the phone on the home screen.
    try:
        _adb("shell", "input", "keyevent", "3")
    except (subprocess.SubprocessError, OSError):
        pass

    text = _flush()
    print(text)
    failed = any(s["ping"]["failures"] or s["dump"]["failures"] or not s["recover_home"]["ok"] for s in report["scenes"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
