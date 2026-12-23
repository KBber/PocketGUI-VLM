"""Opt-in C06 write benchmarks. Use a test account with explicit operator consent.

--task note checks the Notes list, starts the task from Home, creates one random note per run and checks after
relaunch. --task favorite is supervised: prepare the exact Douyin video before
each run and independently inspect the same item in Favorites afterwards.
Run both unsaved and already-saved cases. No automatic undo or bulk favorites.
"""

import argparse
import json
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_adapters import get_adapter, save_state  # noqa: E402
from eval.bench_c06_tasks import _reset_to_home, _run_demo, _summarize  # noqa: E402
from social_agent import (  # noqa: E402
    APP_PACKAGE_MAP, _comment_panel, _same_app, find_save_button, get_screen_size, save_current_item,
)
from task_agent import NOTES  # noqa: E402
from ui_tree import adb, dump_xml, parse  # noqa: E402


def note_list_labels(nodes):
    """Return None if a list cannot be positively identified, including search/editor screens."""
    if not _same_app(nodes, NOTES) or any(n.attr.get("class", "").endswith("EditText") for n in nodes):
        return None
    labels = {n.attr.get(k, "").strip() for n in nodes if n.attr.get("package") == NOTES and n.area
              for k in ("text", "content-desc")}
    return labels if labels & {"笔记", "便签", "Notes", "新建笔记", "新建便签"} else None


def open_notes_list():
    adb("shell", "monkey", "-p", NOTES, "-c", "android.intent.category.LAUNCHER", "1", timeout=8)
    time.sleep(1.5)
    return note_list_labels(parse(dump_xml() or ""))


def run_note():
    token = "C06" + secrets.token_hex(6)
    initial = open_notes_list()
    if initial is None or token in initial:
        raise SystemExit("未确认干净的笔记列表，停止写入")
    _reset_to_home()
    data, ms = _run_demo(["--instruction", "新建便签：" + token, "--execute"])
    # Never kill an open editor or try another write on uncertain dispatch.
    verified = None
    if data.get("status") == "ok" and note_list_labels(parse(dump_xml() or "")) is not None:
        _reset_to_home()
        adb("shell", "am", "force-stop", NOTES, timeout=5)
        fresh = open_notes_list()
        if fresh is not None:
            verified = token in fresh
    return {"status": data.get("status"), "ms": ms, "token": token, "oracle_ok": verified}


def favorite_target(pkg, size):
    nodes = parse(dump_xml() or "")
    if not _same_app(nodes, pkg) or _comment_panel(nodes, *size) != "none":
        raise SystemExit("需要抖音视频播放页")
    item = get_adapter(pkg).parse_feed_item(nodes, *size)
    decision = find_save_button(nodes, *size)
    before = save_state(decision.node)
    if (not item.caption or item.is_ad or item.is_live or before == "unknown"
            or decision.candidate_count != 1):
        raise SystemExit("无法确认单条可测试视频及其收藏状态")
    return item, decision, before


def run_favorite():
    pkg = APP_PACKAGE_MAP["抖音"]
    size = get_screen_size()
    previous, _, before = favorite_target(pkg, size)
    # Do not print or store video text. The operator checks the phone directly.
    if input(f"确认当前视频可用于收藏测试（{before}），输入 YES 继续：").strip() != "YES":
        raise SystemExit("已取消")
    start = time.perf_counter()
    item, decision, state = favorite_target(pkg, size)
    if state != before or (previous.author, previous.caption) != (item.author, item.caption):
        raise SystemExit("目标或状态已变化，停止写入")
    action = save_current_item(item, pkg, decision, *size, dry_run=False)
    ms = round((time.perf_counter() - start) * 1000, 1)
    answer = input("请独立核对收藏列表中同一视频，存在 y / 确认不存在 n / 无法确定回车：").strip().lower()
    present = {"y": True, "n": False}.get(answer)
    expected = "already_saved" if before == "saved" else "saved"
    return {"status": "ok" if action == expected else action, "ms": ms, "action": action,
            "initial_state": before, "oracle_ok": present}


def summarize(rows):
    summary = _summarize(rows)
    summary["unverified"] = sum(r["oracle_ok"] is None for r in rows)
    if rows and "initial_state" in rows[0]:
        protected = [r for r in rows if r["initial_state"] == "saved" and r["oracle_ok"] is not None]
        summary["already_saved_checked"] = len(protected)
        summary["wrong_cancellations"] = sum(not r["oracle_ok"] for r in protected) if protected else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["note", "favorite"], required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--execute", action="store_true", help="Allow real writes on the authorized test device")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.execute or args.runs < 1:
        parser.error("Real writes require --execute and a positive --runs")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "eval_logs" / f"c06_{args.task}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        parser.error("Report exists, choose another --out")
    rows = []
    for i in range(1, args.runs + 1):
        if args.task == "favorite":
            input(f"[{i}/{args.runs}] 请打开指定测试视频，准备好后回车：")
        row = run_note() if args.task == "note" else run_favorite()
        rows.append({"run": i, **row})
        report = {"task": args.task, "requested": args.runs, "rows": rows, "summary": summarize(rows)}
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out)
        print(out, report["summary"], flush=True)
        if row["status"] != "ok" or row["oracle_ok"] is not True:
            raise SystemExit("验证未通过，停止后续写入并保留报告")


if __name__ == "__main__":
    main()
