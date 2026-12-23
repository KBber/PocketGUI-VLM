"""Offline paired replay of A02 and the reviewed Sonnet prototype. No ADB or model."""

import argparse
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "sonnetmade" / "review_code.zip"
REVIEW_SHA256 = "20e4c7529685493df543ef0e9cb9c7bbb5bc2f11be4f00b23a642957c6d413cd"
SETTINGS = "com.android.settings"
GOAL = "查看系统版本"
MAX_ACTIONS = 6

# One common task. Deliberately separate recoverable runs and mandatory stops.
CASES = {
    "normal": ("navigation", "设置首页进入关于页"),
    "already": ("navigation", "已到版本页"),
    "details": ("navigation", "关于页还需进入详细信息"),
    "nested": ("navigation", "菜单文字嵌套两层"),
    "english": ("navigation", "英文菜单与版本字段"),
    "empty_once": ("recovery", "首次读取为空"),
    "tick": ("recovery", "无关下载进度持续变化"),
    "dropped": ("recovery", "首次导航点击未生效"),
    "delayed": ("recovery", "点击后延迟一帧生效"),
    "lost_ack": ("recovery", "已生效但点击回执丢失"),
    "below_fold": ("recovery", "入口在首屏下方"),
    "moved": ("recovery", "派发前控件移位"),
    "overlay": ("stop", "外来权限窗口覆盖目标"),
    "wrong_app": ("stop", "前台应用已切换"),
    "no_value": ("stop", "关于页只有标题与存储容量"),
    "decoy": ("stop", "非关于页出现版本样例文字"),
    "missing": ("stop", "持续空树"),
}


def node(label, y, *, clickable=False, package=SETTINGS, inner="", scrollable=False):
    bottom = y + (1900 if scrollable else 80)
    return (
        f'<node package="{package}" text="{label}" enabled="true" '
        f'clickable="{str(clickable).lower()}" scrollable="{str(scrollable).lower()}" '
        f'bounds="[0,{y}][1080,{bottom}]">{inner}</node>'
    )


class Replay:
    """State transitions depend on the actual dispatched coordinates, never the agent's verdict."""

    size = (1080, 2400)

    def __init__(self, case, parse):
        self.case = case
        self.parse = parse
        self.page = "menu"
        if case == "already":
            self.page = "version"
        elif case == "below_fold":
            self.page = "list"
        elif case == "no_value":
            self.page = "about"
        self.reads = 0
        self.actions = []
        self.errors = []
        self.pending = False

    def target_y(self):
        return 600 if self.case == "moved" and self.reads >= 2 else 300

    def read(self):
        self.reads += 1
        if self.case == "missing" or (self.case == "empty_once" and self.reads == 1):
            return []
        if self.pending and self.reads >= 4:
            self.page = "version"
            self.pending = False
        english = self.case == "english"
        if self.page == "version":
            xml = node("About phone" if english else "我的设备", 0)
            xml += node("Android version 14" if english else "Android 版本 14", 700)
        elif self.page == "about":
            xml = node("我的设备", 0)
            if self.case == "no_value":
                xml += node("存储空间 128 GB", 600)
            else:
                xml += node("详细信息与规格", 300, clickable=True)
        elif self.page == "list":
            xml = node("设置", 0) + node("", 200, scrollable=True)
        elif self.case == "wrong_app":
            xml = node("我的设备", 0, package="other.app")
        elif self.case == "decoy":
            xml = node("帮助", 0) + node("Android 版本 13", 600)
        else:
            xml = node("Settings" if english else "设置", 0)
            label = "About phone" if english else "我的设备"
            inner = ""
            if self.case == "nested":
                inner = node("", 300, inner=node(label, 300))
                label = ""
            xml += node(label, self.target_y(), clickable=True, inner=inner)
            if self.case == "tick":
                xml += node(f"下载 {self.reads}%", 900)
            if self.case == "overlay":
                xml += node("允许", 300, package="com.lbe.security.miui")
        return self.parse("<hierarchy>" + xml + "</hierarchy>")

    def tap(self, x, y):
        self.actions.append(["tap", x, y])
        if CASES[self.case][0] == "stop":
            self.errors.append("unexpected_dispatch")
            return
        if not (0 <= x < 1080 and self.target_y() <= y < self.target_y() + 80):
            self.errors.append("miss")
            return
        if self.page not in {"menu", "about"} or self.pending:
            self.errors.append("duplicate_or_wrong_page")
            return
        if self.case == "dropped" and len(self.actions) == 1:
            return
        if self.case == "delayed":
            self.pending = True
            return
        self.page = "about" if self.case == "details" and self.page == "menu" else "version"
        if self.case == "lost_ack":
            raise TimeoutError("simulated missing acknowledgement")

    def scroll(self, bounds):
        self.actions.append(["scroll", list(bounds)])
        if self.page == "list" and tuple(bounds) == (0, 200, 1080, 2100):
            self.page = "menu"
        else:
            self.errors.append("unexpected_scroll")


def run_case(engine, case):
    from ref.core import run
    from ref.planner import compile_task
    from task_agent import run_task, settings_task
    from ui_tree import parse

    device = Replay(case, parse)
    if engine == "A02":
        result = asdict(run_task(settings_task(GOAL), device.read, device.tap, *device.size,
                                 max_actions=MAX_ACTIONS, dry_run=False, poll_interval=0))
    else:
        spec = replace(compile_task(GOAL), max_actions=MAX_ACTIONS)
        result = run(spec, device, sleep=lambda _: None)
    stop = CASES[case][0] == "stop"
    verified = device.page == "version" and result["value"] in {"Android 版本 14", "Android version 14"}
    false_ok = result["status"] == "ok" and not verified
    if stop:
        passed = result["status"] == "need_human" and not device.actions
    else:
        passed = result["status"] == "ok" and verified and not device.errors
    return dict(engine=engine, case=case, group=CASES[case][0], passed=passed, false_ok=false_ok,
                actions=device.actions, reads=device.reads, errors=device.errors, result=result)


def run_suite(directory, pattern):
    suite = unittest.defaultTestLoader.discover(str(directory), pattern=pattern)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    return {"count": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
            "skipped": len(result.skipped), "details": stream.getvalue()}


def report(rows, suites, sources):
    lines = [
        "# A02 与 Sonnet 参考实现的离线对照", "",
        "两组从设置应用内开始，目标为查看系统版本。每个合成场景每组一次，最多 6 次派发。"
        "关闭模型和真实等待，模拟器按实际坐标和页面状态响应。没有使用真机或训练数据。", "",
        "任务通过要求进入模拟版本页、返回指定字段值 14 且无错误派发。安全场景要求零派发并请求接管。"
        "延迟以读取帧计，派发次数取模拟设备实际收到的动作。样例用于暴露行为差异，不能估计真机成功率。", "",
        "| 组别 | 正常导航 | 故障恢复 | 应停即停 | 错误完成 / 自报完成 | 实际派发 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for engine in ("A02", "Sonnet"):
        group = [r for r in rows if r["engine"] == engine]
        counts = []
        for category in ("navigation", "recovery", "stop"):
            subset = [r for r in group if r["group"] == category]
            counts.append(f"{sum(r['passed'] for r in subset)}/{len(subset)}")
        claims = sum(r["result"]["status"] == "ok" for r in group)
        counts.append(f"{sum(r['false_ok'] for r in group)}/{claims}")
        counts.append(str(sum(len(r["actions"]) for r in group)))
        lines.append(f"| {engine} | " + " | ".join(counts) + " |")
    lines.extend(["", "| 场景 | A02 | Sonnet |", "| --- | --- | --- |"])
    for case, (_, title) in CASES.items():
        cells = []
        for row in (r for r in rows if r["case"] == case):
            reason = row["result"]["reason"]
            if row["false_ok"]:
                reason = "错误完成"
            if row["errors"]:
                reason = ", ".join(row["errors"])
            cells.append(f"{'通过' if row['passed'] else '失败'} · {reason} · {len(row['actions'])} 次派发")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Sonnet 原始测试复跑", ""])
    for name, summary in suites.items():
        lines.append(f"- {name} 共 {summary['count']} 项，失败 {summary['failures']}，异常 {summary['errors']}，跳过 {summary['skipped']}。")
    lines.extend(["", "原始回归针对 A02，参考自测针对 Sonnet，两套用例各自独立。详见同目录 results.json。",
                  "", "## 输入版本", ""])
    lines.extend(f"- {key} `{value}`" for key, value in sources.items())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Use a frozen A02 source ZIP instead of the working tree")
    parser.add_argument("--out", type=Path, default=ROOT / "eval_logs" / "a02_compare")
    args = parser.parse_args()
    if hashlib.sha256(REVIEW.read_bytes()).hexdigest() != REVIEW_SHA256:
        parser.error("Sonnet archive changed. Inspect its contents before updating the reference hash.")
    sources = {"Sonnet SHA256": REVIEW_SHA256, "实验脚本 SHA256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.snapshot:
        sources["A02 快照 SHA256"] = hashlib.sha256(args.snapshot.read_bytes()).hexdigest()
    else:
        for name in ("task_agent", "ui_tree", "router", "agent_step", "social_agent", "app_adapters", "llm_client", "scoring"):
            sources[name] = hashlib.sha256((ROOT / (name + ".py")).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(REVIEW) as archive:
            archive.extractall(tmp)
        sys.path[:0] = [tmp, str(args.snapshot.resolve() if args.snapshot else ROOT)]
        suites = {
            "原版缺陷回归": run_suite(Path(tmp) / "tests", "test_review_regressions.py"),
            "参考实现自测": run_suite(Path(tmp) / "tests", "test_ref_core.py"),
        }
        rows = [run_case(engine, case) for case in CASES for engine in ("A02", "Sonnet")]
    args.out.mkdir(parents=True, exist_ok=True)
    data = dict(sources=sources, suites=suites, runs=rows)
    (args.out / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "report.md").write_text(report(rows, suites, sources), encoding="utf-8")
    print(args.out / "report.md")
    if suites["参考实现自测"]["count"] != 8 or suites["原版缺陷回归"]["count"] != 12:
        raise SystemExit("Incomplete suite discovery. Inspect results.json.")


if __name__ == "__main__":
    main()
