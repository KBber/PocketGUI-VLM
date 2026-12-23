#!/usr/bin/env python3
"""C05: Alternating benchmark comparing `a11y_bridge` vs `uiautomator dump`.

Usage:
    python -X utf8 eval/bench_ui_backend.py --runs 10 --label home

After every `uiautomator dump`, waits for `a11y_bridge.ping()` to reconnect before continuing.
Compares node recall via `a11y_bridge.compare_trees()` as well as downstream outputs of
`foreground_package`, `parse_feed_item`, and `find_save_button`.
Raw XML is never written to Git-tracked paths.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_bridge  # noqa: E402
from app_adapters import get_adapter  # noqa: E402
from social_agent import find_save_button, get_screen_size  # noqa: E402
from ui_tree import dump_uiautomator, foreground_package, parse  # noqa: E402


def _wait_bridge_ready(timeout_s: float = 10.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if a11y_bridge.ping(timeout=1.5) is not None:
            return (time.perf_counter() - t0) * 1000.0
        time.sleep(0.1)
    return -1.0


def _pct(values, p):
    if not values:
        return None
    s = sorted(values)
    if p == 50:
        return round(statistics.median(s), 1)
    idx = min(len(s) - 1, int(len(s) * p / 100))
    return round(s[idx], 1)


def _launch_page(page: dict) -> None:
    import ui_tree

    kind = page.get("kind")
    if kind == "home":
        ui_tree.adb("shell", "input", "keyevent", "3")
    elif kind == "intent":
        ui_tree.adb("shell", "am", "start", "-a", page["action"])
    elif kind == "pkg":
        resolved = ui_tree.adb(
            "shell", "cmd", "package", "resolve-activity", "--brief", page["pkg"], timeout=15
        ).decode("utf-8", "replace")
        component = ""
        for line in reversed(resolved.splitlines()):
            line = line.strip()
            if "/" in line and not line.startswith("priority"):
                component = line
                break
        if not component:
            raise RuntimeError("no_launcher")
        ui_tree.adb("shell", "am", "start", "-n", component, timeout=20)
    else:
        raise ValueError("unknown page kind: " + str(kind))
    time.sleep(2.0)


def bench_screen(label: str, runs: int) -> dict:
    width, height = get_screen_size()
    a11y_times, ui_times, rebind_times = [], [], []
    a11y_ok, ui_ok = 0, 0
    all_recalls, act_recalls = [], []
    pkg_match, save_match, item_match = 0, 0, 0
    compared = 0

    for i in range(runs):
        order = ("a11y", "ui") if i % 2 == 0 else ("ui", "a11y")
        xml_a, xml_u = None, None
        for backend in order:
            if backend == "a11y":
                t0 = time.perf_counter()
                try:
                    meta, body = a11y_bridge.request("dump", timeout=5.0)
                    if meta.get("ok") and body:
                        xml_a = body.decode("utf-8", "replace")
                        a11y_ok += 1
                        a11y_times.append((time.perf_counter() - t0) * 1000.0)
                except a11y_bridge.BridgeError:
                    pass
            else:
                t0 = time.perf_counter()
                xml_u = dump_uiautomator(retries=1)
                if xml_u:
                    ui_ok += 1
                    ui_times.append((time.perf_counter() - t0) * 1000.0)
                rb = _wait_bridge_ready(timeout_s=10.0)
                if rb >= 0:
                    rebind_times.append(rb)

        if xml_a and xml_u:
            compared += 1
            na, nu = parse(xml_a), parse(xml_u)
            cmp = a11y_bridge.compare_trees(xml_u, xml_a)
            if cmp["all"]["recall"] is not None:
                all_recalls.append(cmp["all"]["recall"])
            if cmp["actionable"]["recall"] is not None:
                act_recalls.append(cmp["actionable"]["recall"])

            pa, pu = foreground_package(na), foreground_package(nu)
            if pa == pu:
                pkg_match += 1
            sa = find_save_button(na, width, height)
            su = find_save_button(nu, width, height)
            if sa.point == su.point and sa.layer == su.layer:
                save_match += 1
            ad = get_adapter(pu)
            ia, iu = ad.parse_feed_item(na, width, height), ad.parse_feed_item(nu, width, height)
            if (ia.author, ia.caption, ia.is_live, ia.is_ad) == (iu.author, iu.caption, iu.is_live, iu.is_ad):
                item_match += 1

    return {
        "label": label,
        "runs": runs,
        "compared": compared,
        "a11y": {
            "ok": a11y_ok,
            "success_rate": round(a11y_ok / max(1, runs), 4),
            "p50_ms": _pct(a11y_times, 50),
            "p90_ms": _pct(a11y_times, 90),
        },
        "uiautomator": {
            "ok": ui_ok,
            "success_rate": round(ui_ok / max(1, runs), 4),
            "p50_ms": _pct(ui_times, 50),
            "p90_ms": _pct(ui_times, 90),
        },
        "rebind_p50_ms": _pct(rebind_times, 50),
        "recall_all_mean": round(statistics.mean(all_recalls), 4) if all_recalls else None,
        "recall_actionable_mean": round(statistics.mean(act_recalls), 4) if act_recalls else None,
        "downstream_match": {
            "foreground_package": f"{pkg_match}/{compared}",
            "find_save_button": f"{save_match}/{compared}",
            "parse_feed_item": f"{item_match}/{compared}",
        },
    }


def _suite_summary(pages: list) -> dict:
    a11y_ok = sum(p["a11y"]["ok"] for p in pages)
    ui_ok = sum(p["uiautomator"]["ok"] for p in pages)
    attempts = sum(p["runs"] for p in pages)
    a11y_p90 = [p["a11y"]["p90_ms"] for p in pages if p["a11y"]["p90_ms"] is not None]
    recalls = [p["recall_actionable_mean"] for p in pages if p["recall_actionable_mean"] is not None]
    return {
        "pages": len(pages),
        "attempts_per_backend": attempts,
        "a11y_success_rate": round(a11y_ok / max(1, attempts), 4),
        "uiautomator_success_rate": round(ui_ok / max(1, attempts), 4),
        "a11y_p90_ms_max": max(a11y_p90) if a11y_p90 else None,
        "recall_actionable_mean": round(statistics.mean(recalls), 4) if recalls else None,
        "meets_c05": bool(
            attempts
            and a11y_ok / attempts >= 0.99
            and a11y_p90
            and max(a11y_p90) < 500
            and recalls
            and statistics.mean(recalls) >= 0.99
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare a11y_bridge vs uiautomator dump on current screen")
    ap.add_argument("--runs", type=int, default=10, help="Alternating pairs to run")
    ap.add_argument("--label", default="screen", help="Label for current screen")
    ap.add_argument("--pages", default="", help="C05 page catalog JSON; launches each page then benches")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    if args.pages:
        catalog = json.loads(Path(args.pages).read_text(encoding="utf-8"))
        page_reports = []
        for page in catalog:
            try:
                _launch_page(page)
            except Exception as e:
                page_reports.append({"label": page.get("id"), "error": type(e).__name__, "runs": args.runs,
                                     "a11y": {"ok": 0, "success_rate": 0, "p50_ms": None, "p90_ms": None},
                                     "uiautomator": {"ok": 0, "success_rate": 0, "p50_ms": None, "p90_ms": None},
                                     "compared": 0, "recall_all_mean": None, "recall_actionable_mean": None,
                                     "rebind_p50_ms": None, "downstream_match": {}})
                continue
            page_reports.append(bench_screen(page.get("id") or "page", args.runs))
        report = {"suite": "c05", "runs_per_page": args.runs, "pages": page_reports, "summary": _suite_summary(page_reports)}
    else:
        report = bench_screen(args.label, args.runs)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
