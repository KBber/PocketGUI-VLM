#!/usr/bin/env python3
"""
PocketGUI-VLM 真机自动点击演示脚本（含 Hybrid 无障碍树中心吸附 · 零外部依赖）
放置位置：直接放到你电脑的 D:\\pocketgui_test\\ 目录（与 adb.exe 同级）。

运行方式（在 D:\\pocketgui_test\\ 的 PowerShell 中）：
    python demo_auto_tap.py
    python demo_auto_tap.py --goal 查看系统版本
    python demo_auto_tap.py --goal 查看系统版本 --execute

核心特性：
    1. 自动截屏 + 同步导出 uiautomator 控件树（Hybrid 感知）
    2. 端侧 3B VLM 推理输出归一化坐标（UTF-8 脚本防 Windows 中文乱码）
    3. 控件中心吸附（BBox Center Snapping）：若模型点中文字边缘（如“抖音”底边），
       自动吸附至所属最小可点击父控件的几何中心再执行点击
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple

REMOTE_DIR = "/data/local/tmp/pocketgui"
SYSTEM_PROMPT = (
    "你是运行在手机端侧的GUI操作助手。请先在<think></think>中简短分析界面元素位置，"
    "再在<answer></answer>中输出严格JSON动作，坐标范围[0,1000]。"
)
BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def find_adb() -> str:
    local_adb = Path(__file__).resolve().parent / "adb.exe"
    if local_adb.exists():
        return str(local_adb)
    found = shutil.which("adb") or shutil.which("adb.exe")
    if found:
        return found
    raise FileNotFoundError("未找到 adb.exe，请把本脚本放到 D:\\pocketgui_test\\（与 adb.exe 同目录）。")


def run_adb(adb: str, *args: str, check: bool = True) -> str:
    cmd = [adb, *args]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and res.returncode != 0:
        raise RuntimeError(f"ADB 命令失败: {' '.join(cmd)}\n{res.stderr.strip()}")
    return res.stdout + ("\n" + res.stderr if res.stderr else "")


def get_screen_size(adb: str) -> Tuple[int, int]:
    out = run_adb(adb, "shell", "wm", "size")
    matches = re.findall(r"(\d+)x(\d+)", out)
    if not matches:
        return 1080, 2400
    w, h = matches[-1]
    return int(w), int(h)


def parse_point(output_text: str) -> Optional[Tuple[int, int, str]]:
    """同时兼容微调后的 <answer> JSON 格式和原生 <points> 标签。"""
    m_ans = re.search(r"<answer>\s*(\{.*?\})\s*</answer>", output_text, re.DOTALL)
    if m_ans:
        try:
            data = json.loads(m_ans.group(1))
            if "point" in data and len(data["point"]) == 2:
                return int(round(float(data["point"][0]))), int(round(float(data["point"][1]))), "JSON"
        except Exception:
            pass

    m_pt = re.search(r'x1="(\d+(?:\.\d+)?)"\s+y1="(\d+(?:\.\d+)?)"', output_text)
    if m_pt:
        return int(round(float(m_pt.group(1)))), int(round(float(m_pt.group(2)))), "POINTS_TAG"

    return None


def snap_to_clickable_center(
    xml_text: str, px: int, py: int, screen_w: int, screen_h: int, margin: int = 16
) -> Tuple[int, int, Optional[str]]:
    """
    无障碍树中心吸附（BBox Center Snapping）：
    查找包含 (px, py)（允许 margin 像素边缘容差）的最小可点击父控件，
    将边缘/文字点击点自动吸附到该控件几何中心。
    """
    if not xml_text or "<hierarchy" not in xml_text:
        return px, py, None

    try:
        # 剔除 adb 输出前缀，保留纯 XML
        xml_clean = xml_text[xml_text.find("<hierarchy"):]
        root = ET.fromstring(xml_clean)
    except Exception:
        return px, py, None

    screen_area = screen_w * screen_h
    best_area = float("inf")
    best_center: Optional[Tuple[int, int]] = None
    best_info: Optional[str] = None

    for node in root.iter("node"):
        if node.attrib.get("clickable") != "true":
            continue
        m = BOUNDS_RE.match(node.attrib.get("bounds", ""))
        if not m:
            continue
        x1, y1, x2, y2 = map(int, m.groups())
        area = (x2 - x1) * (y2 - y1)
        # 过滤掉覆盖整屏或大半屏的容器节点
        if area <= 0 or area > screen_area * 0.6:
            continue

        if (x1 - margin) <= px <= (x2 + margin) and (y1 - margin) <= py <= (y2 + margin):
            if area < best_area:
                best_area = area
                best_center = ((x1 + x2) // 2, (y1 + y2) // 2)
                label = node.attrib.get("text") or node.attrib.get("content-desc") or "可点击控件"
                best_info = f"{label} [{x1},{y1}][{x2},{y2}]"

    if best_center:
        return best_center[0], best_center[1], best_info
    return px, py, None


def infer_on_phone(
    adb: str, instruction: str, threads: int = 4, max_tokens: int = 384, ui_backend: str = "uiautomator",
) -> Tuple[str, str]:
    # 1. 在手机本地同步截屏 + 导出当前界面控件树（a11y 模式下严禁调用 uiautomator dump 以免解绑无障碍服务）
    print(f"\n[1/3] 正在截取手机屏幕并采集无障碍控件树 (backend={ui_backend})...")
    run_adb(adb, "shell", "screencap", "-p", f"{REMOTE_DIR}/live_screen.png")
    if ui_backend == "a11y":
        import a11y_bridge
        ui_xml = a11y_bridge.dump_xml(retries=2) or ""
    else:
        run_adb(adb, "shell", "rm", "-f", f"{REMOTE_DIR}/live_ui.xml", check=False)
        run_adb(adb, "shell", "uiautomator", "dump", f"{REMOTE_DIR}/live_ui.xml", check=False)
        ui_xml = run_adb(adb, "shell", "cat", f"{REMOTE_DIR}/live_ui.xml", check=False)

    # 2. 用 UTF-8 (LF) 写入临时脚本并推送到手机，彻底绕开 Windows 中文乱码
    safe_sys = SYSTEM_PROMPT.replace("'", "'\"'\"'")
    safe_user = f"请点击目标控件：{instruction}".replace("'", "'\"'\"'")

    sh_content = (
        "#!/system/bin/sh\n"
        f"cd {REMOTE_DIR}\n"
        "export LD_LIBRARY_PATH=.\n"
        "./llama-mtmd-cli \\\n"
        "  -m pocketgui-3b-q4_k_m.gguf \\\n"
        "  --mmproj mmproj-f16.gguf \\\n"
        "  --image live_screen.png \\\n"
        "  --no-mmproj-offload \\\n"
        f"  --image-min-tokens 256 --image-max-tokens {max_tokens} \\\n"
        f"  -c 2048 -t {threads} -n 128 --temp 0.0 \\\n"
        f"  -sys '{safe_sys}' \\\n"
        f"  -p '{safe_user}'\n"
    )

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", suffix=".sh", delete=False) as tf:
        tf.write(sh_content)
        local_sh = tf.name

    try:
        run_adb(adb, "push", local_sh, f"{REMOTE_DIR}/run_once.sh")
    finally:
        if os.path.exists(local_sh):
            os.remove(local_sh)

    # 3. 手机端侧执行推理
    print(f"[2/3] 手机端侧 VLM 正在看图并计算点击坐标（线程={threads}，约需 25~35 秒）...")
    out = run_adb(adb, "shell", "sh", f"{REMOTE_DIR}/run_once.sh", check=False)
    return out, ui_xml


def adb_input_text(text: str, use_adb_keyboard: bool = True, timeout: int = 8) -> None:
    """Input text on Android (supports Chinese via ADBKeyBoard ADB_INPUT_B64 broadcast, ASCII fallback)."""
    import base64
    from ui_tree import adb

    if use_adb_keyboard or not text.isascii():
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        adb("shell", "am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", b64, timeout=timeout)
    else:
        safe = text.replace(" ", "%s")
        adb("shell", "input", "text", safe, timeout=timeout)


def run_goal(args, width: int, height: int) -> int:
    from dataclasses import asdict
    from llm_client import chat
    from task_agent import SETTINGS, compile_goal, run_task
    from ui_tree import adb, dump_xml, parse

    def select(prompt, grammar):
        return chat([{"role": "user", "content": prompt}], grammar=grammar, max_tokens=16, timeout=10)[0]

    def do_shell(cmd: str) -> str:
        return adb("shell", *cmd.split(), timeout=5).decode("utf-8", "replace")

    def do_launch(pkg: str) -> None:
        if pkg == SETTINGS:
            adb("shell", "am", "start", "-a", "android.settings.SETTINGS", "-p", pkg, timeout=5)
        else:
            adb("shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1", timeout=8)

    def do_scroll(bounds):
        x1, y1, x2, y2 = bounds
        cx = (x1 + x2) // 2
        sy = int(y1 + (y2 - y1) * 0.78)
        ey = int(y1 + (y2 - y1) * 0.22)
        adb("shell", "input", "swipe", str(cx), str(sy), str(cx), str(ey), "320", timeout=8)

    raw_goal = args.instruction or args.goal
    task = compile_goal(raw_goal, shell=do_shell if args.execute else None)
    if task is None:
        print(json.dumps({"status": "unsupported", "instruction": raw_goal}, ensure_ascii=False, indent=2))
        return 2

    backend = getattr(args, "ui_backend", None) or os.environ.get("POCKETGUI_UI_BACKEND", "uiautomator").strip().lower()
    if backend == "a11y":
        from a11y_executor import A11yActionRejected, A11ySession

        session = A11ySession(width, height, dump_retries=2)
        rejection_reason: Optional[str] = None

        def a11y_tap(x: int, y: int) -> None:
            nonlocal rejection_reason
            try:
                session.tap_xy(x, y)
            except A11yActionRejected as exc:
                rejection_reason = f"a11y_{exc.reason}"
                raise OSError(rejection_reason) from exc

        def a11y_scroll(bounds) -> None:
            nonlocal rejection_reason
            try:
                session.scroll_bounds(bounds)
            except A11yActionRejected as exc:
                rejection_reason = f"a11y_{exc.reason}"
                raise OSError(rejection_reason) from exc

        def a11y_back() -> None:
            nonlocal rejection_reason
            try:
                session.back()
            except A11yActionRejected as exc:
                rejection_reason = f"a11y_{exc.reason}"
                raise OSError(rejection_reason) from exc

        result = run_task(
            task,
            read=session.read_nodes,
            tap=a11y_tap,
            launch=do_launch,
            scroll=a11y_scroll,
            back=a11y_back,
            input_text=adb_input_text,
            width=width, height=height, dry_run=not args.execute,
            max_nav_retries=getattr(args, "nav_retries", 1),
            llm_select=select if args.use_llm else None,
        )
        if rejection_reason and result.status != "ok":
            result.reason = rejection_reason
    else:
        result = run_task(
            task,
            read=lambda: parse(dump_xml(retries=1) or ""),
            tap=lambda x, y: adb("shell", "input", "tap", str(x), str(y), timeout=5),
            launch=do_launch,
            scroll=do_scroll,
            back=lambda: adb("shell", "input", "keyevent", "4", timeout=5),
            input_text=adb_input_text,
            width=width, height=height, dry_run=not args.execute,
            max_nav_retries=getattr(args, "nav_retries", 1),
            llm_select=select if args.use_llm else None,
        )
    out_payload = asdict(result)
    out_payload["ui_backend"] = backend
    print(json.dumps(out_payload, ensure_ascii=False, indent=2))
    return 0 if result.status in ("ok", "dry_run") else 2


def main():
    from task_agent import GOALS

    parser = argparse.ArgumentParser(description="PocketGUI 单步点击与多任务目标导航")
    parser.add_argument("--goal", choices=GOALS, help="从当前页面规划预置目标，默认只预览下一步")
    parser.add_argument("--instruction", default="", help="自然语言任务指令（如：打开深色模式 / 查看安卓版本 / 新建便签：周五交报告）")
    parser.add_argument("--execute", action="store_true", help="执行目标导航并验证结果")
    parser.add_argument("--use-llm", action="store_true", help="使用本地模型消歧同名候选")
    parser.add_argument("--nav-retries", type=int, default=1, help="幂等导航点击最大尝试次数（默认 1，设为 2 可从单次吞点击恢复）")
    parser.add_argument(
        "--ui-backend",
        choices=("uiautomator", "a11y"),
        default=os.environ.get("POCKETGUI_UI_BACKEND", "uiautomator").strip().lower(),
        help="控件树读取与动作执行后端（默认读取 POCKETGUI_UI_BACKEND 或 uiautomator；a11y 走身份核验桥接）",
    )
    args = parser.parse_args()
    if not (args.goal or args.instruction) and (args.execute or args.use_llm):
        parser.error("--execute 和 --use-llm 仅适用于 --goal 或 --instruction")
    adb = find_adb()
    devices = run_adb(adb, "devices")
    if "\tdevice" not in devices:
        print("未检测到已授权的 Android 手机，请检查 USB 连接与 USB 调试开关。")
        print(devices)
        sys.exit(1)

    width, height = get_screen_size(adb)
    if args.goal or args.instruction:
        return run_goal(args, width, height)
    print(f"已连接手机 | 屏幕分辨率: {width}x{height} | 已启用 Hybrid 控件中心吸附")
    print("提示：请保持手机屏幕常亮。输入 q 退出。\n")

    while True:
        instruction = input("请输入要点击的目标（例如：抖音 / 设置 / 搜索框）> ").strip()
        if not instruction:
            continue
        if instruction.lower() in ("q", "quit", "exit"):
            break

        raw_out, ui_xml = infer_on_phone(adb, instruction, ui_backend=args.ui_backend)

        lines = [ln for ln in raw_out.splitlines() if ln.strip()]
        print("\n--- 手机端侧模型输出 ---")
        for ln in lines[-10:]:
            print(ln)
        print("------------------------")

        parsed = parse_point(raw_out)
        if not parsed:
            print("未能从输出中解析出有效坐标，请换一个更具体的控件描述重试。\n")
            continue

        nx, ny, fmt = parsed
        raw_px = max(0, min(width - 1, int(round(nx / 1000.0 * width))))
        raw_py = max(0, min(height - 1, int(round(ny / 1000.0 * height))))

        # 触发 Hybrid 控件中心吸附
        final_px, final_py, snapped_info = snap_to_clickable_center(ui_xml, raw_px, raw_py, width, height)

        print(f"\n[3/3] 视觉模型原始预测 ({fmt}): 归一化 [{nx}, {ny}] => 像素 ({raw_px}, {raw_py})")
        if snapped_info:
            print(f"      -> 触发中心吸附！命中控件: {snapped_info} => 修正点击中心 ({final_px}, {final_py})")
        else:
            print(f"      -> 未匹配到更小可点击容器，沿用原始视觉坐标 ({final_px}, {final_py})")

        confirm = input("按【回车】立即让手机自动点击该位置，输入 n 取消 > ").strip().lower()
        if confirm == "n":
            print("已取消点击。\n")
            continue

        tap_out = run_adb(adb, "shell", "input", "tap", str(final_px), str(final_py), check=False)
        if "SecurityException" in tap_out or "INJECT_EVENTS" in tap_out:
            print("点击被系统拦截！请检查开发者选项中的【USB 调试（安全设置）】。\n")
        else:
            print(f"已执行自动点击 ({final_px}, {final_py})！快看你的手机屏幕。\n")


if __name__ == "__main__":
    sys.exit(main())
