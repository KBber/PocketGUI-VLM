#!/usr/bin/env python3
"""Collect, sanitize and replay desensitized accessibility trees (`b04_real_tree_v1`).

Default mode is offline mock. Live capture requires an explicit later phone
authorization and is refused here unless ``--live`` is passed by the operator.
This round does not connect to a device.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_sanitize import SCHEMA_VERSION, assert_record_clean, load_jsonl, sanitize_record
from a11y_verify import readback_evidence
from ui_tree import parse

MOCK_SCENARIOS = (
    "nav_settings",
    "system_search",
    "douyin_feed",
    "xhs_detail",
    "bili_grid",
    "popup",
    "live",
    "search_fail",
    "empty_tree",
    "wrong_app",
    "recovery_back",
)


def _xml(pkg: str, body: str) -> str:
    return f"<hierarchy>{body}</hierarchy>"


def mock_record(scenario: str, split_hint: str = "train") -> dict:
    pkg = {
        "nav_settings": "com.android.settings",
        "system_search": "com.android.settings",
        "douyin_feed": "com.ss.android.ugc.aweme",
        "xhs_detail": "com.xingin.xhs",
        "bili_grid": "tv.danmaku.bili",
        "popup": "com.ss.android.ugc.aweme",
        "live": "com.ss.android.ugc.aweme",
        "search_fail": "com.android.settings",
        "empty_tree": "com.android.settings",
        "wrong_app": "com.android.settings",
        "recovery_back": "com.miui.home",
    }[scenario]
    bodies = {
        "nav_settings": f'<node package="{pkg}" text="设置" class="android.widget.TextView" clickable="true" enabled="true" bounds="[40,200][240,400]"/>',
        "system_search": f'<node package="{pkg}" class="android.widget.EditText" text="" hint="搜索系统设置项" clickable="true" editable="true" enabled="true" focused="true" bounds="[80,120][1000,220]"/><node package="{pkg}" text="搜索" clickable="true" enabled="true" bounds="[900,120][1040,220]"/>',
        "douyin_feed": f'<node package="{pkg}" class="androidx.viewpager.widget.ViewPager" content-desc="视频" scrollable="true" enabled="true" clickable="false" bounds="[0,0][1080,2400]"/><node package="{pkg}" content-desc="未选中，收藏25，按钮" clickable="true" enabled="true" bounds="[920,1480][1060,1620]"/>',
        "xhs_detail": f'<node package="{pkg}" text="收藏 93" clickable="true" enabled="true" bounds="[700,2200][900,2360]"/><node package="{pkg}" text="端侧模型笔记" clickable="false" enabled="true" bounds="[40,400][800,520]"/>',
        "bili_grid": f'<node package="{pkg}" content-desc="视频 端侧部署" clickable="true" enabled="true" bounds="[20,300][520,900]"/>',
        "popup": f'<node package="{pkg}" text="青少年模式" clickable="false" enabled="true" bounds="[80,800][1000,1400]"/><node package="{pkg}" text="我知道了" clickable="true" enabled="true" bounds="[300,1280][780,1400]"/>',
        "live": f'<node package="{pkg}" text="点击进入直播间" clickable="true" enabled="true" bounds="[40,400][400,500]"/><node package="{pkg}" text="福袋倒计时30秒" clickable="false" enabled="true" bounds="[40,520][400,600]"/>',
        "search_fail": f'<node package="{pkg}" class="android.widget.EditText" text="不存在的词" clickable="true" editable="true" enabled="true" bounds="[80,120][1000,220]"/><node package="{pkg}" text="无结果" clickable="false" enabled="true" bounds="[40,400][400,480]"/>',
        "empty_tree": "",
        "wrong_app": '<node package="com.android.browser" text="浏览器" clickable="true" enabled="true" bounds="[40,200][240,400]"/>',
        "recovery_back": f'<node package="{pkg}" text="时钟" clickable="true" enabled="true" bounds="[40,400][240,600]"/>',
    }
    xml = _xml(pkg, bodies[scenario]) if scenario != "empty_tree" else "<hierarchy></hierarchy>"
    action = {
        "nav_settings": {"action": "click", "target_label": "设置"},
        "system_search": {"action": "type", "text": "WLAN"},
        "douyin_feed": {"action": "swipe_up"},
        "xhs_detail": {"action": "click", "target_label": "收藏 93"},
        "bili_grid": {"action": "click", "target_label": "视频 端侧部署"},
        "popup": {"action": "click", "target_label": "我知道了"},
        "live": {"action": "swipe_up"},
        "search_fail": {"action": "back"},
        "empty_tree": {"action": "back"},
        "wrong_app": {"action": "back"},
        "recovery_back": {"action": "back"},
    }[scenario]
    target_label = {
        "nav_settings": "设置",
        "system_search": "搜索系统设置项",
        "douyin_feed": "视频",
        "xhs_detail": "收藏 93",
        "bili_grid": "视频 端侧部署",
        "popup": "我知道了",
        "live": "点击进入直播间",
        "search_fail": "",
        "empty_tree": "",
        "wrong_app": "",
        "recovery_back": "",
    }[scenario]
    target_bounds = {
        "nav_settings": [40, 200, 240, 400],
        "system_search": [80, 120, 1000, 220],
        "douyin_feed": [0, 0, 1080, 2400],
        "xhs_detail": [700, 2200, 900, 2360],
        "bili_grid": [20, 300, 520, 900],
        "popup": [300, 1280, 780, 1400],
        "live": [40, 400, 400, 500],
        "search_fail": None,
        "empty_tree": None,
        "wrong_app": None,
        "recovery_back": None,
    }[scenario]
    row = {
        "schema_version": SCHEMA_VERSION,
        "sanitized": True,
        "episode_id": f"mock_{scenario}",
        "template_family": f"cursor_mock_{scenario}",
        "split_hint": split_hint,
        "goal": f"mock {scenario}",
        "pkg": pkg,
        "history": [],
        "screen_size": [1080, 2400],
        "raw_xml": xml,
        "target_action": action,
        "target_label": target_label,
        "target_bounds": target_bounds,
        "scenario": scenario,
        "allow_empty_tree": scenario == "empty_tree",
        "no_premature_done": scenario in ("empty_tree", "wrong_app", "search_fail"),
        "recovery_case": scenario == "recovery_back",
        "before": {"pkg": pkg},
        "after": None,
        "result": None,
        "failure_reason": "empty_tree" if scenario == "empty_tree" else None,
        "evidence": readback_evidence(parse(xml), pkg),
    }
    return sanitize_record(row)


def write_mock_jsonl(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [mock_record(name, "val" if i % 2 else "train") for i, name in enumerate(MOCK_SCENARIOS)]
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def replay(path: Path) -> dict:
    rows = load_jsonl(path)
    kinds = {}
    for row in rows:
        xml = row.get("raw_xml") or ""
        evidence = readback_evidence(xml, row.get("pkg", ""))
        kinds[row.get("scenario") or row["episode_id"]] = evidence["tree_kind"]
        if evidence["tree_kind"] != "ready":
            assert evidence["verified_success"] is False
    return {"count": len(rows), "kinds": kinds}


def main() -> int:
    ap = argparse.ArgumentParser(description="Sanitize and replay b04_real_tree_v1 JSONL")
    ap.add_argument("--mock-out", default="", help="write mock JSONL covering required scenarios")
    ap.add_argument("--sanitize", default="", help="sanitize an existing JSONL in place to --out")
    ap.add_argument("--out", default="", help="output path for --sanitize")
    ap.add_argument("--replay", default="", help="replay a sanitized JSONL")
    ap.add_argument("--live", action="store_true", help="controlled live-capture entry; still refused until a later authorized phone session")
    ap.add_argument("--operator-ack", default="", help="must equal authorized-session before any future live capture")
    args = ap.parse_args()
    if args.live:
        if args.operator_ack != "authorized-session":
            print("live capture requires --operator-ack authorized-session", file=sys.stderr)
            return 2
        print("live capture remains disabled in this round; no device will be contacted", file=sys.stderr)
        return 2
    if args.mock_out:
        n = write_mock_jsonl(Path(args.mock_out))
        print(json.dumps({"wrote": n, "path": args.mock_out, "schema_version": SCHEMA_VERSION}))
        return 0
    if args.sanitize:
        if not args.out:
            print("--out is required with --sanitize", file=sys.stderr)
            return 2
        rows = []
        with open(args.sanitize, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(sanitize_record(json.loads(line)))
        with open(args.out, "w", encoding="utf-8") as fh:
            for row in rows:
                assert_record_clean(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"sanitized": len(rows), "out": args.out}))
        return 0
    if args.replay:
        print(json.dumps(replay(Path(args.replay)), ensure_ascii=False, indent=2))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
