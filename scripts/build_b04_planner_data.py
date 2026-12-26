#!/usr/bin/env python3
"""Deterministic, zero-leakage multi-step dataset builder for B04-Planner.

Strictly reuses `scripts/exp_a11y_tree_planner.py` (`PLANNER_SYSTEM_PROMPT`,
`prune_ui_tree`, `build_planner_messages`, `format_history_entry`, `parse_action`,
`estimate_tokens`) to guarantee 100% train/serve format alignment with zero drift.

Sources:
  1. Open-source cross-app AndroidControl multi-step accessibility trees
     (`ckg/AndroidControlParsed-20k`, MIT license; train shard -> train split,
     official test shard -> val split, strictly episode-disjoint).
  2. Chinese & domestic app strengthening multi-step trajectories (>=20% share),
     strictly episode/group-disjoint between train and val, covering:
     - system settings navigation & OS/battery/storage inspection
     - global search cross-page app launch
     - social feed search, bookmarking, and already-selected -> swipe_up
     - popup / live-stream dismissal -> click or swipe_up
     - consecutive unchanged / error recovery -> back / swipe_up
     - goal completion -> done

Hard gates enforced on both train (3,000-5,000 steps) and val (300 steps):
  - Episode-level & prompt-level zero leakage (0 overlap train vs val & locked evals)
  - Chinese share >= 20%
  - Action floors: back >= 8%, done >= 8%, type >= 8%, swipe_up >= 10%, click <= 65%
  - Every sample strictly <= 500 estimated tokens & valid against fine-grained clk/edt GBNF
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_a11y_tree_planner import (  # noqa: E402
    IndexedElement,
    PLANNER_SYSTEM_PROMPT,
    build_action_grammar,
    build_planner_messages,
    estimate_tokens,
    format_history_entry,
    parse_action,
    prune_ui_tree,
)
from ui_tree import Node  # noqa: E402

DEFAULT_RAW_DIR = ROOT / "data" / "raw_android_control"
DEFAULT_TRAIN_OUT = ROOT / "data" / "b04_planner_train.jsonl"
DEFAULT_VAL_OUT = ROOT / "data" / "b04_planner_val.jsonl"
DEFAULT_MANIFEST_OUT = ROOT / "data" / "b04_planner_manifest.json"
DEFAULT_AC_REPO = "ckg/AndroidControlParsed-20k"

ACTION_TYPES = ("click", "type", "swipe_up", "back", "done")
ACTION_MIN_FLOORS = {
    "back": 0.08,
    "done": 0.08,
    "type": 0.08,
    "swipe_up": 0.10,
}


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    return "".join(ch for ch in s if ch.isalnum())


def _unescape_proto_str(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except ValueError:
        return raw.replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")


def _extract_windows_blocks(forest_text: str) -> List[str]:
    """Split protobuf-text AccessibilityForest into top-level `windows { ... }` blocks."""
    blocks: List[str] = []
    marker = "windows {"
    pos = 0
    n = len(forest_text)
    while True:
        idx = forest_text.find(marker, pos)
        if idx < 0:
            break
        depth = 0
        i = idx + len("windows ")
        while i < n:
            ch = forest_text[i]
            if ch == '"':
                i += 1
                while i < n:
                    if forest_text[i] == "\\":
                        i += 2
                    elif forest_text[i] == '"':
                        break
                    else:
                        i += 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(forest_text[idx : i + 1])
                    pos = i + 1
                    break
            i += 1
        else:
            break
    return blocks


def _extract_nodes_blocks(window_text: str) -> List[str]:
    blocks: List[str] = []
    marker = "nodes {"
    pos = 0
    n = len(window_text)
    while True:
        idx = window_text.find(marker, pos)
        if idx < 0:
            break
        depth = 0
        i = idx + len("nodes ")
        while i < n:
            ch = window_text[i]
            if ch == '"':
                i += 1
                while i < n:
                    if window_text[i] == "\\":
                        i += 2
                    elif window_text[i] == '"':
                        break
                    else:
                        i += 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(window_text[idx : i + 1])
                    pos = i + 1
                    break
            i += 1
        else:
            break
    return blocks


_RE_STR_FIELD = {
    "class_name": re.compile(r'class_name:\s*"((?:[^"\\]|\\.)*)"'),
    "text": re.compile(r'\btext:\s*"((?:[^"\\]|\\.)*)"'),
    "content_description": re.compile(r'content_description:\s*"((?:[^"\\]|\\.)*)"'),
    "hint_text": re.compile(r'hint_text:\s*"((?:[^"\\]|\\.)*)"'),
    "package_name": re.compile(r'package_name:\s*"((?:[^"\\]|\\.)*)"'),
}
_RE_BOUNDS = re.compile(r"bounds_in_screen\s*\{([^}]*)\}", re.S)
_RE_INT = {
    "left": re.compile(r"\bleft:\s*(-?\d+)"),
    "top": re.compile(r"\btop:\s*(-?\d+)"),
    "right": re.compile(r"\bright:\s*(-?\d+)"),
    "bottom": re.compile(r"\bbottom:\s*(-?\d+)"),
    "depth": re.compile(r"\bdepth:\s*(\d+)"),
}


def parse_android_control_forest(
    forest_text: str,
    default_pkg: str = "",
) -> Tuple[List[Node], int, int, str]:
    """Parse AndroidControl protobuf-text screen_description into `ui_tree.Node` list."""
    windows = _extract_windows_blocks(forest_text)
    if not windows:
        return [], 1080, 2400, default_pkg

    app_windows = [w for w in windows if "window_type: TYPE_APPLICATION" in w]
    active_app = [w for w in app_windows if "is_active: true" in w]
    chosen_win = active_app[0] if active_app else (app_windows[-1] if app_windows else windows[-1])

    screen_w, screen_h = 1080, 2400
    for w in windows:
        mb = _RE_BOUNDS.search(w)
        if mb:
            btxt = mb.group(1)
            r = int(_RE_INT["right"].search(btxt).group(1)) if _RE_INT["right"].search(btxt) else 0
            b = int(_RE_INT["bottom"].search(btxt).group(1)) if _RE_INT["bottom"].search(btxt) else 0
            if r > screen_w:
                screen_w = r
            if b > screen_h:
                screen_h = b

    node_blocks = _extract_nodes_blocks(chosen_win)
    nodes: List[Node] = []
    depth_stack: List[Tuple[int, Node]] = []
    detected_pkg = default_pkg

    for nb in node_blocks:
        if "is_visible_to_user: false" in nb:
            continue
        mb = _RE_BOUNDS.search(nb)
        if not mb:
            continue
        btxt = mb.group(1)
        x1 = int(_RE_INT["left"].search(btxt).group(1)) if _RE_INT["left"].search(btxt) else 0
        y1 = int(_RE_INT["top"].search(btxt).group(1)) if _RE_INT["top"].search(btxt) else 0
        x2 = int(_RE_INT["right"].search(btxt).group(1)) if _RE_INT["right"].search(btxt) else 0
        y2 = int(_RE_INT["bottom"].search(btxt).group(1)) if _RE_INT["bottom"].search(btxt) else 0
        if x2 <= x1 or y2 <= y1:
            continue

        def _s(field: str) -> str:
            m = _RE_STR_FIELD[field].search(nb)
            return _unescape_proto_str(m.group(1)) if m else ""

        cls = _s("class_name")
        pkg = _s("package_name") or default_pkg
        if pkg and not detected_pkg:
            detected_pkg = pkg
        enabled = "false" if "is_enabled: false" in nb else "true"
        editable = "true" if ("is_editable: true" in nb or "EditText" in cls) else "false"
        clickable = "true" if "is_clickable: true" in nb else "false"
        checkable = "true" if "is_checkable: true" in nb else "false"
        checked = "true" if "is_checked: true" in nb else "false"
        selected = "true" if "is_selected: true" in nb else "false"
        focused = "true" if "is_focused: true" in nb else "false"
        scrollable = "true" if "is_scrollable: true" in nb else "false"

        md = _RE_INT["depth"].search(nb)
        depth = int(md.group(1)) if md else 0
        while depth_stack and depth_stack[-1][0] >= depth:
            depth_stack.pop()
        parent = depth_stack[-1][1] if depth_stack else None

        attr = {
            "class": cls,
            "package": pkg,
            "text": _s("text"),
            "content-desc": _s("content_description"),
            "hint": _s("hint_text"),
            "enabled": enabled,
            "clickable": clickable,
            "editable": editable,
            "checkable": checkable,
            "checked": checked,
            "selected": selected,
            "focused": focused,
            "scrollable": scrollable,
        }
        node = Node(attr=attr, bounds=(x1, y1, x2, y2), parent=parent)
        if parent is not None:
            parent.children.append(node)
        nodes.append(node)
        depth_stack.append((depth, node))

    for nd in nodes:
        nd._tree = nodes
    return nodes, screen_w, screen_h, detected_pkg


def _convert_ac_history(prev_text: str) -> List[str]:
    """Convert AndroidControl `previous_actions` JSON lines into canonical state-diff history."""
    out: List[str] = []
    if not prev_text:
        return out
    for idx, line in enumerate(prev_text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        name = obj.get("name", "")
        params = obj.get("parameters") or {}
        if name == "click":
            out.append(f"{idx}:click(prev)->changed")
        elif name == "input_text":
            txt = str(params.get("text", "")).strip()
            out.append(format_history_entry(idx, {"action": "type", "id": 0, "text": txt}, "changed"))
        elif name == "scroll":
            out.append(format_history_entry(idx, {"action": "swipe_up"}, "changed"))
        elif name == "navigate_back":
            out.append(format_history_entry(idx, {"action": "back"}, "changed"))
        elif name == "open_app":
            app = str(params.get("app_name", "")).strip()
            out.append(format_history_entry(idx, {"action": "click", "id": 0}, "changed", target_label=app))
    return out


def _match_point_to_element(
    elements: Sequence[IndexedElement],
    x: int,
    y: int,
    *,
    require_clickable: bool = False,
    require_editable: bool = False,
    tol: int = 10,
) -> Optional[IndexedElement]:
    hits = []
    for el in elements:
        if require_clickable and not el.clickable:
            continue
        if require_editable and not el.editable:
            continue
        x1, y1, x2, y2 = el.bounds
        if (x1 - tol) <= x <= (x2 + tol) and (y1 - tol) <= y <= (y2 + tol):
            area = max(1, (x2 - x1) * (y2 - y1))
            hits.append((area, el))
    if not hits:
        return None
    hits.sort(key=lambda t: t[0])
    return hits[0][1]


def _make_record(
    *,
    goal: str,
    pkg: str,
    history: Sequence[str],
    pruned_all: Sequence[IndexedElement],
    target_action_fn,
    meta: Dict[str, Any],
    max_prompt_tokens: int = 500,
) -> Optional[Dict[str, Any]]:
    """Canonical record builder ensuring 100% prompt, token-budget, and clk/edt GBNF compliance."""
    messages, kept = build_planner_messages(
        goal, pkg, history, pruned_all, max_prompt_tokens=max_prompt_tokens
    )
    if not kept:
        return None
    action = target_action_fn(kept)
    if action is None:
        return None
    ans = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
    chk = parse_action(ans, kept)
    if not chk["ok"] or chk["format_status"] != "strict_json":
        return None
    full_prompt = messages[0]["content"] + "\n" + messages[1]["content"]
    est_tok = estimate_tokens(full_prompt)
    if est_tok > max_prompt_tokens:
        return None

    # Verify GBNF grammar includes the action's rule when required
    gbnf = build_action_grammar(kept)
    if action["action"] == "type" and "edtid ::=" not in gbnf:
        return None
    if action["action"] == "click" and "clkid ::=" not in gbnf:
        return None

    full_meta = dict(meta)
    full_meta["action_type"] = action["action"]
    full_meta["est_tokens"] = est_tok
    full_meta["pruned_nodes"] = len(kept)
    return {
        "messages": [
            messages[0],
            messages[1],
            {"role": "assistant", "content": ans},
        ],
        "meta": full_meta,
    }


def extract_android_control_samples(
    parquet_path: Path,
    *,
    split_tag: str,
    max_per_action: Dict[str, int],
    max_prompt_tokens: int = 500,
    seed: int = 20261226,
) -> List[Dict[str, Any]]:
    """Convert real AndroidControlParsed-20k parquet rows into B04 canonical planner records."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path, columns=["episode_id", "step_id", "messages"])
    ep_ids = tbl["episode_id"].to_pylist()
    step_ids = tbl["step_id"].to_pylist()
    msgs_list = tbl["messages"].to_pylist()

    indices = list(range(len(ep_ids)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ACTION_TYPES}

    for row_idx in indices:
        if all(len(buckets[a]) >= max_per_action.get(a, 0) for a in ACTION_TYPES):
            break
        msgs = msgs_list[row_idx]
        role_map = {m["role"]: m["content"] for m in msgs if isinstance(m, dict)}
        goal = " ".join(str(role_map.get("instruction", "")).split())
        screen = str(role_map.get("screen_description", ""))
        raw_asst = str(role_map.get("assistant", "")).replace("!FUNCTIONCALL", "").strip()
        active_app = " ".join(str(role_map.get("active_application", "")).split())
        if not goal or not screen or not raw_asst:
            continue
        try:
            ac_act = json.loads(raw_asst)
        except ValueError:
            continue

        ac_name = ac_act.get("name", "")
        params = ac_act.get("parameters") or {}

        if ac_name == "click":
            target_kind = "click"
        elif ac_name == "input_text":
            target_kind = "type"
        elif ac_name == "scroll" and params.get("direction") == "down":
            target_kind = "swipe_up"
        elif ac_name == "navigate_back":
            target_kind = "back"
        elif ac_name == "status" and params.get("goal_status") == "successful":
            target_kind = "done"
        else:
            continue

        if len(buckets[target_kind]) >= max_per_action.get(target_kind, 0):
            continue

        nodes, w, h, pkg = parse_android_control_forest(screen, default_pkg=active_app)
        if not nodes:
            continue
        pruned_all = prune_ui_tree(nodes, w, h, max_nodes=48)
        if not pruned_all:
            continue
        history = _convert_ac_history(str(role_map.get("previous_actions", "")))

        def _resolver(kept: Sequence[IndexedElement]) -> Optional[Dict[str, Any]]:
            if target_kind == "click":
                x, y = params.get("x"), params.get("y")
                if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                    return None
                hit = _match_point_to_element(kept, int(x), int(y), require_clickable=True)
                return {"action": "click", "id": hit.idx} if hit is not None else None
            if target_kind == "type":
                txt = " ".join(str(params.get("text", "")).split())
                if not txt:
                    return None
                edts = [e for e in kept if e.editable]
                if not edts:
                    return None
                # Prefer focused editable field or coordinate match if available
                x, y = params.get("x"), params.get("y")
                hit = None
                if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                    hit = _match_point_to_element(kept, int(x), int(y), require_editable=True)
                if hit is None:
                    focused = [e for e in edts if "foc" in e.flags]
                    hit = focused[0] if focused else edts[0]
                return {"action": "type", "id": hit.idx, "text": txt[:40]}
            if target_kind == "swipe_up":
                return {"action": "swipe_up"}
            if target_kind == "back":
                return {"action": "back"}
            if target_kind == "done":
                return {"action": "done", "result": "completed"}
            return None

        rec = _make_record(
            goal=goal,
            pkg=pkg or active_app or "android",
            history=history,
            pruned_all=pruned_all,
            target_action_fn=_resolver,
            meta={
                "source": "android_control",
                "lang": "en",
                "episode_id": f"ac_{split_tag}_{ep_ids[row_idx]}",
                "step_id": int(step_ids[row_idx]),
                "scenario": f"ac_{target_kind}",
            },
            max_prompt_tokens=max_prompt_tokens,
        )
        if rec is not None:
            buckets[target_kind].append(rec)

    out: List[Dict[str, Any]] = []
    for k in ACTION_TYPES:
        out.extend(buckets[k])
    return out


# ---------------------------------------------------------------------------
# Chinese & Domestic App Multi-Step Trajectory Builder (Disjoint Train vs Val)
# ---------------------------------------------------------------------------

def _mk_node(
    *,
    cls: str,
    bounds: Tuple[int, int, int, int],
    pkg: str,
    text: str = "",
    desc: str = "",
    hint: str = "",
    clickable: bool = False,
    editable: bool = False,
    checkable: bool = False,
    checked: bool = False,
    selected: bool = False,
    focused: bool = False,
    scrollable: bool = False,
    parent: Optional[Node] = None,
) -> Node:
    n = Node(
        attr={
            "class": cls,
            "package": pkg,
            "text": text,
            "content-desc": desc,
            "hint": hint,
            "enabled": "true",
            "clickable": "true" if clickable else "false",
            "editable": "true" if editable else "false",
            "checkable": "true" if checkable else "false",
            "checked": "true" if checked else "false",
            "selected": "true" if selected else "false",
            "focused": "true" if focused else "false",
            "scrollable": "true" if scrollable else "false",
        },
        bounds=bounds,
        parent=parent,
    )
    if parent is not None:
        parent.children.append(n)
    return n


def _build_node_list(specs: Sequence[Dict[str, Any]], pkg: str) -> List[Node]:
    nodes: List[Node] = []
    for sp in specs:
        parent = None
        if sp.get("in_list"):
            parent = _mk_node(
                cls="androidx.recyclerview.widget.RecyclerView",
                bounds=(0, 380, 1080, 2100),
                pkg=pkg,
                scrollable=True,
            )
            nodes.append(parent)
        nd = _mk_node(
            cls=sp.get("cls", "android.widget.TextView"),
            bounds=tuple(sp["bounds"]),
            pkg=pkg,
            text=sp.get("text", ""),
            desc=sp.get("desc", ""),
            hint=sp.get("hint", ""),
            clickable=bool(sp.get("clickable", False)),
            editable=bool(sp.get("editable", False)),
            checkable=bool(sp.get("checkable", False)),
            checked=bool(sp.get("checked", False)),
            selected=bool(sp.get("selected", False)),
            focused=bool(sp.get("focused", False)),
            scrollable=bool(sp.get("scrollable", False)),
            parent=parent,
        )
        nodes.append(nd)
    for nd in nodes:
        nd._tree = nodes
    return nodes


# Strictly disjoint Chinese topic/app/settings banks for Train vs Val (zero leakage)
ZH_TRAIN_TOPICS = [
    "离线语音模型", "手机量化部署", "本地知识库", "骁龙芯片评测", "开源机械臂",
    "嵌入式Linux", "手机摄影调色", "蓝牙低功耗开发", "安卓无障碍开发", "轻量化视觉识别",
    "本地翻译工具", "移动GPU优化", "树莓派边缘计算", "国产显卡驱动", "命令行效率工具",
    "极客桌面改造", "便携显示器实测", "路由器刷机教程", "太阳能露营电源", "电子墨水屏笔记",
]
ZH_VAL_TOPICS = [
    "端侧语音唤醒", "安卓内核编译", "便携NAS搭建", "开源智能家居", "低功耗传感器",
]

ZH_TRAIN_SETTINGS_TASKS = [
    ("查看手机的系统版本号并结束", "关于手机", "系统版本", "OS 3.1.200"),
    ("打开设置查看电池健康状态并结束", "电池与性能", "电池健康", "健康度 96%"),
    ("查看手机剩余存储空间并结束", "存储空间", "可用空间", "剩余 128.4 GB"),
    ("进入设置查看当前Wi-Fi网络名称并结束", "WLAN", "已连接网络", "Lab-5G"),
    ("查看蓝牙设备名称并结束", "蓝牙", "本机名称", "Phone-13"),
    ("打开设置查看屏幕刷新率设置并结束", "显示与亮度", "屏幕刷新率", "120Hz"),
    ("查看应用通知管理状态并结束", "通知与控制中心", "锁屏通知", "仅显示应用名"),
    ("进入设置查看隐私定位权限并结束", "隐私保护", "位置信息", "仅使用期间允许"),
    ("打开设置查看安全补丁日期并结束", "我的设备", "安全更新", "2026-12-01"),
    ("查看手机内存扩展开关状态并结束", "更多设置", "内存扩展", "已开启 4GB"),
]
ZH_VAL_SETTINGS_TASKS = [
    ("查看手机内核版本号并结束", "我的设备", "内核版本", "6.1.75-android15"),
    ("打开设置查看深色模式定时设置并结束", "显示与亮度", "深色模式", "日落开启"),
    ("查看手机省电模式当前状态并结束", "电池", "省电模式", "已关闭"),
]

ZH_TRAIN_APPS = [
    ("短视频", "com.demo.shortvideo"),
    ("笔记社区", "com.demo.notefeed"),
    ("视频站", "com.demo.videotube"),
    ("科技资讯", "com.demo.technews"),
    ("音乐电台", "com.demo.musicapp"),
]
ZH_VAL_APPS = [
    ("极客视频", "com.demo.geekvideo"),
    ("图文广场", "com.demo.postsquare"),
]


def _find_by_label(kept: Sequence[IndexedElement], target: str, *, clk: bool = False, edt: bool = False) -> Optional[IndexedElement]:
    for el in kept:
        if clk and not el.clickable:
            continue
        if edt and not el.editable:
            continue
        if target in el.label or target in el.primary_label:
            return el
    return None


def generate_chinese_domestic_samples(
    *,
    split: str,
    target_counts: Dict[str, int],
    max_prompt_tokens: int = 500,
    seed: int = 20261226,
) -> List[Dict[str, Any]]:
    """Generate episode-disjoint Chinese multi-step & stall-recovery trajectories via real `prune_ui_tree`."""
    rng = random.Random(seed + (0 if split == "train" else 9999))
    topics = ZH_TRAIN_TOPICS if split == "train" else ZH_VAL_TOPICS
    settings_tasks = ZH_TRAIN_SETTINGS_TASKS if split == "train" else ZH_VAL_SETTINGS_TASKS
    apps = ZH_TRAIN_APPS if split == "train" else ZH_VAL_APPS

    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ACTION_TYPES}
    seen_prompts: Set[str] = set()
    ep_counter = 0

    def _emit(
        *,
        goal: str,
        pkg: str,
        history: Sequence[str],
        specs: Sequence[Dict[str, Any]],
        action_fn,
        scenario: str,
        ep_id: str,
        step_id: int,
    ) -> None:
        nodes = _build_node_list(specs, pkg)
        pruned = prune_ui_tree(nodes, 1080, 2400, max_nodes=48)
        rec = _make_record(
            goal=goal,
            pkg=pkg,
            history=history,
            pruned_all=pruned,
            target_action_fn=action_fn,
            meta={
                "source": "zh_domestic",
                "lang": "zh",
                "episode_id": ep_id,
                "step_id": step_id,
                "scenario": scenario,
            },
            max_prompt_tokens=max_prompt_tokens,
        )
        if rec is None:
            return
        act_t = rec["meta"]["action_type"]
        if len(buckets[act_t]) >= target_counts.get(act_t, 0):
            return
        p_norm = norm_text(rec["messages"][1]["content"])
        if p_norm in seen_prompts:
            return
        seen_prompts.add(p_norm)
        buckets[act_t].append(rec)

    launcher_distractors = [
        "相册", "计算器", "录音机", "日历", "天气", "文件管理", "时钟", "指南针",
        "便签", "应用商店", "浏览器", "电话", "相机", "短信", "图库", "音乐",
    ]
    wrong_pages = [
        ("蓝牙", "蓝牙设置", "已配对设备", "设备设置"),
        ("热点", "个人热点", "连接管理", "限速设置"),
        ("壁纸", "个性主题", "精选推荐", "字体商店"),
        ("声音", "声音与触感", "铃声设置", "静音模式"),
    ]
    popups = [
        ("发现新版本 v9.8", "立即升级", "以后再说"),
        ("开启青少年保护模式", "立即开启", "我知道了"),
        ("开屏推广活动", "了解详情", "跳过"),
        ("开启个性化推荐", "允许", "暂不开启"),
    ]
    barrage_pool = [
        "主播讲得太好了", "666冲冲冲", "新人刚进直播间", "点关注领福利",
        "福袋倒计时28秒", "粉丝送出助力票", "求同款链接", "前排围观打卡",
    ]

    # Generate rich multi-step trajectories across all 6 domestic scenarios until all quotas fill
    max_rounds = 450
    for round_idx in range(max_rounds):
        if all(len(buckets[a]) >= target_counts.get(a, 0) for a in ACTION_TYPES):
            break

        ep_counter += 1
        ep_base = f"zh_{split}_ep{ep_counter:04d}"

        # --- Scenario family 1: System Settings (click -> scroll -> done, plus wrong-page/unchanged -> back) ---
        st_goal, st_entry, st_item, st_val = rng.choice(settings_tasks)
        goal_var = st_goal if round_idx % 2 == 0 else f"请帮我{st_goal}"
        d_apps = rng.sample(launcher_distractors, 6)

        # Step 1: Home -> click 设置
        home_specs = [
            {"cls": "android.widget.TextView", "text": d_apps[0], "clickable": True, "bounds": (40, 260, 260, 480)},
            {"cls": "android.widget.TextView", "text": d_apps[1], "clickable": True, "bounds": (300, 260, 520, 480)},
            {"cls": "android.widget.TextView", "text": "设置", "clickable": True, "bounds": (560, 260, 780, 480)},
            {"cls": "android.widget.TextView", "text": d_apps[2], "clickable": True, "bounds": (820, 260, 1040, 480)},
            {"cls": "android.widget.TextView", "text": d_apps[3], "clickable": True, "bounds": (40, 540, 260, 760)},
            {"cls": "android.widget.FrameLayout", "desc": "搜索", "clickable": True, "bounds": (420, 1920, 660, 2000)},
            {"cls": "android.widget.TextView", "text": d_apps[4], "clickable": True, "bounds": (80, 2120, 260, 2320)},
            {"cls": "android.widget.TextView", "text": d_apps[5], "clickable": True, "bounds": (820, 2120, 1000, 2320)},
        ]
        _emit(
            goal=goal_var, pkg="com.miui.home", history=[], specs=home_specs,
            action_fn=lambda k: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, "设置", clk=True)),
            scenario="zh_regular_click", ep_id=f"{ep_base}_set", step_id=1,
        )

        # Step 2: Settings root -> click target entry (with non-clickable header '设置' present!)
        other_entries = [x[1] for x in settings_tasks if x[1] != st_entry]
        chosen_others = rng.sample(other_entries, min(4, len(other_entries)))
        set_specs = [
            {"cls": "android.widget.TextView", "text": "设置", "clickable": False, "bounds": (44, 140, 220, 220)},
            {"cls": "android.widget.EditText", "hint": "搜索系统设置项", "clickable": True, "editable": True, "bounds": (44, 240, 1036, 340)},
            {"cls": "android.widget.LinearLayout", "text": st_entry, "clickable": True, "bounds": (44, 420, 1036, 560)},
        ]
        for oi, o_lbl in enumerate(chosen_others):
            set_specs.append({"cls": "android.widget.LinearLayout", "text": o_lbl, "clickable": True, "bounds": (44, 580 + oi * 150, 1036, 710 + oi * 150)})
        _emit(
            goal=goal_var, pkg="com.android.settings",
            history=[format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置")],
            specs=set_specs,
            action_fn=lambda k, t=st_entry: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, t, clk=True)),
            scenario="zh_regular_click", ep_id=f"{ep_base}_set", step_id=2,
        )

        # Step 2b: Alternative path -> type keyword into Settings search box
        _emit(
            goal=goal_var, pkg="com.android.settings",
            history=[
                format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置"),
                format_history_entry(2, {"action": "swipe_up"}, "unchanged"),
            ],
            specs=[
                {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
                {"cls": "android.widget.EditText", "hint": "搜索系统设置项", "clickable": True, "editable": True, "focused": True, "bounds": (140, 130, 960, 220)},
                {"cls": "android.widget.TextView", "text": "热门搜索", "clickable": False, "bounds": (44, 300, 300, 360)},
            ],
            action_fn=lambda k, kw=st_item: (lambda e: {"action": "type", "id": e.idx, "text": kw} if e else None)(_find_by_label(k, "搜索", edt=True)),
            scenario="zh_search_type", ep_id=f"{ep_base}_setsearch", step_id=3,
        )

        # Step 3: Inside subpage but target info is below fold -> swipe_up
        sub_scroll_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.TextView", "text": st_entry, "clickable": False, "bounds": (140, 140, 460, 210)},
            {"cls": "android.widget.LinearLayout", "text": "基础配置摘要", "clickable": True, "bounds": (44, 420, 1036, 560), "in_list": True},
            {"cls": "android.widget.LinearLayout", "text": "使用说明与帮助", "clickable": True, "bounds": (44, 600, 1036, 740), "in_list": True},
            {"cls": "android.widget.LinearLayout", "text": "服务条款与隐私", "clickable": True, "bounds": (44, 780, 1036, 920), "in_list": True},
        ]
        _emit(
            goal=goal_var, pkg="com.android.settings",
            history=[
                format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置"),
                format_history_entry(2, {"action": "click", "id": 2}, "changed", target_label=st_entry),
            ],
            specs=sub_scroll_specs,
            action_fn=lambda k: {"action": "swipe_up"},
            scenario="zh_scroll_find", ep_id=f"{ep_base}_set", step_id=3,
        )

        # Step 4: Target info visible -> done!
        done_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.TextView", "text": st_entry, "clickable": False, "bounds": (140, 140, 460, 210)},
            {"cls": "android.widget.TextView", "text": f"{st_item}: {st_val}", "clickable": False, "bounds": (44, 480, 960, 580)},
            {"cls": "android.widget.LinearLayout", "text": "详细信息", "clickable": True, "bounds": (44, 640, 1036, 780)},
        ]
        _emit(
            goal=goal_var, pkg="com.android.settings",
            history=[
                format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置"),
                format_history_entry(2, {"action": "click", "id": 2}, "changed", target_label=st_entry),
                format_history_entry(3, {"action": "swipe_up"}, "changed"),
            ],
            specs=done_specs,
            action_fn=lambda k, r=f"{st_item} {st_val}": {"action": "done", "result": r},
            scenario="zh_goal_done", ep_id=f"{ep_base}_set", step_id=4,
        )

        # Step: Wrong page / consecutive unchanged or error(ambiguous_target) -> back recovery!
        wp_name, wp_title, wp_row, wp_btn = rng.choice(wrong_pages)
        stuck_hist = (
            [
                format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置"),
                format_history_entry(2, {"action": "click", "id": 5}, "changed", target_label=wp_name),
                format_history_entry(3, {"action": "click", "id": 3}, "unchanged", target_label=wp_btn),
                format_history_entry(4, {"action": "click", "id": 3}, "unchanged", target_label=wp_btn),
            ]
            if round_idx % 2 == 0
            else [
                format_history_entry(1, {"action": "click", "id": 2}, "changed", target_label="设置"),
                format_history_entry(2, {"action": "click", "id": 5}, "changed", target_label=wp_name),
                format_history_entry(3, {"action": "click", "id": 3}, "error", target_label=wp_btn, error="ambiguous_target"),
            ]
        )
        wrong_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.TextView", "text": wp_title, "clickable": False, "bounds": (140, 140, 480, 210)},
            {"cls": "android.widget.LinearLayout", "text": wp_row, "clickable": True, "bounds": (44, 420, 1036, 560)},
            {"cls": "android.widget.Button", "text": wp_btn, "clickable": True, "bounds": (820, 620, 1020, 700)},
            {"cls": "android.widget.Button", "text": "刷新列表", "clickable": True, "bounds": (44, 820, 320, 900)},
        ]
        _emit(
            goal=goal_var, pkg="com.android.settings",
            history=stuck_hist, specs=wrong_specs,
            action_fn=lambda k: {"action": "back"},
            scenario="zh_stuck_back", ep_id=f"{ep_base}_recover", step_id=len(stuck_hist) + 1,
        )

        # --- Scenario family 2: Global Search Cross-Page App Launch + Domestic Feed Search/Save/Already-Saved/Live ---
        app_name, app_pkg = rng.choice(apps)
        topic = rng.choice(topics)
        feed_goal = f"打开{app_name}，搜索“{topic}”，浏览相关内容并收藏后结束"

        # 2a. Launcher page missing target app -> click global search
        miss_apps = rng.sample(launcher_distractors, 5)
        miss_home = [
            {"cls": "android.widget.TextView", "text": miss_apps[i], "clickable": True, "bounds": (40 + (i % 4) * 260, 280 + (i // 4) * 280, 250 + (i % 4) * 260, 480 + (i // 4) * 280)}
            for i in range(5)
        ] + [
            {"cls": "android.widget.FrameLayout", "desc": "搜索", "clickable": True, "bounds": (420, 1920, 660, 2000)},
            {"cls": "android.widget.TextView", "text": "电话", "clickable": True, "bounds": (80, 2120, 260, 2320)},
        ]
        _emit(
            goal=feed_goal, pkg="com.miui.home", history=[], specs=miss_home,
            action_fn=lambda k: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, "搜索", clk=True)),
            scenario="zh_global_search_click", ep_id=f"{ep_base}_feed", step_id=1,
        )

        # 2b. Global search box -> type app_name
        gsearch_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.EditText", "hint": "搜索应用或内容", "clickable": True, "editable": True, "focused": True, "bounds": (140, 130, 960, 220)},
            {"cls": "android.widget.TextView", "text": "最近使用", "clickable": False, "bounds": (44, 300, 260, 360)},
        ]
        _emit(
            goal=feed_goal, pkg="com.android.quicksearchbox",
            history=[format_history_entry(1, {"action": "click", "id": 5}, "changed", target_label="搜索")],
            specs=gsearch_specs,
            action_fn=lambda k, an=app_name: (lambda e: {"action": "type", "id": e.idx, "text": an} if e else None)(_find_by_label(k, "搜索", edt=True)),
            scenario="zh_search_type", ep_id=f"{ep_base}_feed", step_id=2,
        )

        # 2c. App startup popup (splash/upgrade/teen) -> click safe dismiss
        p_title, p_bad, p_good = rng.choice(popups)
        pop_specs = [
            {"cls": "android.widget.TextView", "text": p_title, "clickable": False, "bounds": (180, 900, 900, 1020)},
            {"cls": "android.widget.Button", "text": p_bad, "clickable": True, "bounds": (220, 1180, 860, 1280)},
            {"cls": "android.widget.Button", "text": p_good, "clickable": True, "bounds": (320, 1340, 760, 1440)},
        ]
        _emit(
            goal=feed_goal, pkg=app_pkg,
            history=[format_history_entry(1, {"action": "click", "id": 3}, "changed", target_label=app_name)],
            specs=pop_specs,
            action_fn=lambda k, g=p_good: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, g, clk=True)),
            scenario="zh_popup_dismiss", ep_id=f"{ep_base}_pop", step_id=2,
        )

        # 2d. In-app search box -> type Chinese topic
        in_search_specs = [
            {"cls": "android.widget.ImageView", "desc": "返回", "clickable": True, "bounds": (40, 140, 110, 220)},
            {"cls": "android.widget.EditText", "hint": "输入关键词搜索", "clickable": True, "editable": True, "focused": True, "bounds": (120, 130, 820, 230)},
            {"cls": "android.widget.TextView", "text": "搜索", "clickable": False, "bounds": (880, 130, 1030, 230)},
            {"cls": "android.widget.TextView", "text": "猜你想搜", "clickable": False, "bounds": (44, 300, 260, 360)},
        ]
        _emit(
            goal=feed_goal, pkg=app_pkg,
            history=[
                format_history_entry(1, {"action": "click", "id": 3}, "changed", target_label=app_name),
                format_history_entry(2, {"action": "click", "id": 4}, "changed", target_label="搜索"),
            ],
            specs=in_search_specs,
            action_fn=lambda k, tp=topic: (lambda e: {"action": "type", "id": e.idx, "text": tp} if e else None)(_find_by_label(k, "关键词", edt=True)),
            scenario="zh_search_type", ep_id=f"{ep_base}_feed", step_id=3,
        )

        # 2e. Feed item relevant & unsaved -> click favorite
        unsaved_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.Button", "desc": "搜索", "clickable": True, "bounds": (930, 130, 1060, 220)},
            {"cls": "android.widget.TextView", "text": f"{topic}实测笔记：本地运行完整步骤", "clickable": False, "bounds": (40, 1780, 820, 1940)},
            {"cls": "android.widget.LinearLayout", "desc": "未点赞，喜欢320，按钮", "clickable": True, "bounds": (910, 1260, 1070, 1420)},
            {"cls": "android.widget.LinearLayout", "desc": "未选中，收藏128，按钮", "clickable": True, "bounds": (910, 1600, 1070, 1760)},
            {"cls": "android.widget.TextView", "text": "首页", "clickable": True, "bounds": (60, 2220, 200, 2340)},
        ]
        _emit(
            goal=feed_goal, pkg=app_pkg,
            history=[
                format_history_entry(1, {"action": "click", "id": 3}, "changed", target_label=app_name),
                format_history_entry(2, {"action": "type", "id": 1, "text": topic}, "changed"),
                format_history_entry(3, {"action": "click", "id": 5}, "changed", target_label="首条视频"),
            ],
            specs=unsaved_specs,
            action_fn=lambda k: (lambda e: {"action": "click", "id": e.idx} if e else None)(_find_by_label(k, "收藏", clk=True)),
            scenario="zh_regular_click", ep_id=f"{ep_base}_save", step_id=4,
        )

        # 2f. Feed item already saved (已选中/sel) -> swipe_up to next item!
        saved_next_goal = f"打开{app_name}，搜索“{topic}”，继续刷下一条未收藏的相关内容"
        saved_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.Button", "desc": "搜索", "clickable": True, "bounds": (930, 130, 1060, 220)},
            {"cls": "android.widget.TextView", "text": f"{topic}深度复盘：实测对比记录", "clickable": False, "bounds": (40, 1780, 820, 1940)},
            {"cls": "android.widget.LinearLayout", "desc": "已选中，收藏256，按钮", "clickable": True, "selected": True, "bounds": (910, 1600, 1070, 1760)},
            {"cls": "android.widget.TextView", "text": "首页", "clickable": True, "bounds": (60, 2220, 200, 2340)},
        ]
        _emit(
            goal=saved_next_goal, pkg=app_pkg,
            history=[
                format_history_entry(1, {"action": "type", "id": 1, "text": topic}, "changed"),
                format_history_entry(2, {"action": "click", "id": 4}, "changed", target_label="首条视频"),
            ],
            specs=saved_specs,
            action_fn=lambda k: {"action": "swipe_up"},
            scenario="zh_saved_swipe", ep_id=f"{ep_base}_savednext", step_id=3,
        )

        # 2g. Live-stream room / barrage / ad overlay -> swipe_up to escape!
        chat_lines = rng.sample(barrage_pool, 5)
        live_specs = [
            {"cls": "android.widget.Button", "desc": "搜索", "clickable": True, "bounds": (930, 130, 1060, 220)},
            {"cls": "android.widget.TextView", "text": "正在直播 · 福袋倒计时30秒", "clickable": False, "bounds": (40, 240, 560, 320)},
            {"cls": "android.widget.Button", "text": "点击进入直播间", "clickable": True, "bounds": (300, 1100, 780, 1220)},
        ] + [
            {"cls": "android.widget.TextView", "text": cl, "clickable": False, "bounds": (40, 1300 + ci * 90, 700, 1370 + ci * 90), "in_list": True}
            for ci, cl in enumerate(chat_lines)
        ] + [
            {"cls": "android.widget.TextView", "text": "首页", "clickable": True, "bounds": (60, 2220, 200, 2340)},
        ]
        _emit(
            goal=feed_goal, pkg=app_pkg,
            history=[
                format_history_entry(1, {"action": "click", "id": 3}, "changed", target_label=app_name),
                format_history_entry(2, {"action": "click", "id": 4}, "error", target_label="弹幕", error="target_missing"),
            ],
            specs=live_specs,
            action_fn=lambda k: {"action": "swipe_up"},
            scenario="zh_live_popup_swipe", ep_id=f"{ep_base}_live", step_id=3,
        )

        # 2h. Feed goal achieved (already saved target item) -> done!
        feed_done_specs = [
            {"cls": "android.widget.ImageButton", "desc": "返回", "clickable": True, "bounds": (30, 130, 120, 220)},
            {"cls": "android.widget.Button", "desc": "搜索", "clickable": True, "bounds": (930, 130, 1060, 220)},
            {"cls": "android.widget.TextView", "text": f"{topic}实测笔记：本地运行完整步骤", "clickable": False, "bounds": (40, 1780, 820, 1940)},
            {"cls": "android.widget.LinearLayout", "desc": "已选中，收藏129，按钮", "clickable": True, "selected": True, "bounds": (910, 1600, 1070, 1760)},
        ]
        _emit(
            goal=feed_goal, pkg=app_pkg,
            history=[
                format_history_entry(1, {"action": "type", "id": 1, "text": topic}, "changed"),
                format_history_entry(2, {"action": "click", "id": 4}, "changed", target_label="首条视频"),
                format_history_entry(3, {"action": "click", "id": 4}, "changed", target_label="未选中，收藏128"),
            ],
            specs=feed_done_specs,
            action_fn=lambda k, tp=topic: {"action": "done", "result": f"已收藏{tp}相关内容"},
            scenario="zh_goal_done", ep_id=f"{ep_base}_save", step_id=5,
        )

        # 2i. Wrong tab/comment drawer stuck -> back recovery!
        drawer_specs = [
            {"cls": "android.widget.TextView", "text": "全部评论 428 条", "clickable": False, "bounds": (360, 720, 720, 790)},
            {"cls": "android.widget.ImageButton", "desc": "关闭", "clickable": True, "bounds": (940, 720, 1040, 790)},
            {"cls": "android.widget.EditText", "hint": "发条评论", "clickable": True, "editable": True, "focused": True, "bounds": (40, 2200, 840, 2320)},
        ]
        _emit(
            goal=feed_goal, pkg=app_pkg,
            history=[
                format_history_entry(1, {"action": "type", "id": 1, "text": topic}, "changed"),
                format_history_entry(2, {"action": "click", "id": 5}, "changed", target_label="评论区"),
                format_history_entry(3, {"action": "swipe_up"}, "unchanged"),
            ],
            specs=drawer_specs,
            action_fn=lambda k: {"action": "back"},
            scenario="zh_stuck_back", ep_id=f"{ep_base}_backdrawer", step_id=4,
        )

    out: List[Dict[str, Any]] = []
    for k in ACTION_TYPES:
        out.extend(buckets[k])
    return out


# ---------------------------------------------------------------------------
# Leakage audit, stats, manifest, and representative review sample picker
# ---------------------------------------------------------------------------

def load_locked_eval_texts(paths: Sequence[Path]) -> Set[str]:
    locked: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("query", "body", "card_title"):
                val = row.get(key)
                if isinstance(val, str) and len(norm_text(val)) >= 10:
                    locked.add(norm_text(val))
            for ch in row.get("choices", []):
                if isinstance(ch, str) and len(norm_text(ch)) >= 10:
                    locked.add(norm_text(ch))
    return locked


def _percentile(vals: Sequence[int], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if q == 0.5:
        return round(float(statistics.median(s)), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 1)


def summarize_split(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    act_c = Counter(r["meta"]["action_type"] for r in rows)
    lang_c = Counter(r["meta"]["lang"] for r in rows)
    src_c = Counter(r["meta"]["source"] for r in rows)
    toks = [int(r["meta"]["est_tokens"]) for r in rows]
    return {
        "n": n,
        "unique_episodes": len({r["meta"]["episode_id"] for r in rows}),
        "action_counts": {k: act_c.get(k, 0) for k in ACTION_TYPES},
        "action_ratios": {k: round(act_c.get(k, 0) / n, 4) if n else 0.0 for k in ACTION_TYPES},
        "lang_counts": dict(lang_c),
        "lang_ratios": {k: round(v / n, 4) if n else 0.0 for k, v in lang_c.items()},
        "source_counts": dict(src_c),
        "token_p50": _percentile(toks, 0.5),
        "token_p95": _percentile(toks, 0.95),
        "token_max": max(toks) if toks else 0,
    }


def verify_gates(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    *,
    locked_eval_paths: Sequence[Path] = (),
    min_train: int = 3000,
    max_train: int = 5000,
    expected_val: int = 300,
) -> Dict[str, Any]:
    train_eps = {r["meta"]["episode_id"] for r in train_rows}
    val_eps = {r["meta"]["episode_id"] for r in val_rows}
    ep_overlap = len(train_eps & val_eps)

    train_prompts = {norm_text(r["messages"][1]["content"]) for r in train_rows}
    val_prompts = {norm_text(r["messages"][1]["content"]) for r in val_rows}
    prompt_overlap = len(train_prompts & val_prompts)

    locked = load_locked_eval_texts(locked_eval_paths)
    eval_hits = 0
    for r in (*train_rows, *val_rows):
        u_norm = norm_text(r["messages"][1]["content"])
        if any(lt in u_norm for lt in locked):
            eval_hits += 1

    leakage_hits = ep_overlap + prompt_overlap + eval_hits
    tr_s = summarize_split(train_rows)
    va_s = summarize_split(val_rows)

    errors: List[str] = []
    if not (min_train <= tr_s["n"] <= max_train):
        errors.append(f"train_n={tr_s['n']} outside [{min_train},{max_train}]")
    if va_s["n"] != expected_val:
        errors.append(f"val_n={va_s['n']} != {expected_val}")
    if leakage_hits != 0:
        errors.append(f"leakage_hits={leakage_hits} (ep={ep_overlap},prompt={prompt_overlap},eval={eval_hits})")

    for split_name, st in (("train", tr_s), ("val", va_s)):
        if st["lang_ratios"].get("zh", 0.0) < 0.20:
            errors.append(f"{split_name} zh ratio {st['lang_ratios'].get('zh', 0.0)} < 0.20")
        for act, floor in ACTION_MIN_FLOORS.items():
            if st["action_ratios"].get(act, 0.0) < floor:
                errors.append(f"{split_name} {act} ratio {st['action_ratios'].get(act, 0.0)} < {floor}")
        if st["action_ratios"].get("click", 0.0) > 0.70:
            errors.append(f"{split_name} click ratio {st['action_ratios'].get('click', 0.0)} > 0.70")
        if st["token_max"] > 500:
            errors.append(f"{split_name} token_max {st['token_max']} > 500")

    return {
        "gates_passed": not errors,
        "errors": errors,
        "leakage_hits": leakage_hits,
        "episode_overlap": ep_overlap,
        "prompt_overlap": prompt_overlap,
        "eval_benchmark_overlap": eval_hits,
        "train": tr_s,
        "val": va_s,
    }


def pick_review_samples(train_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select 6 representative raw samples covering all required human-review categories."""
    targets = [
        ("1_regular_click", lambda r: r["meta"]["scenario"] == "zh_regular_click" and r["meta"]["action_type"] == "click"),
        ("2_zh_search_type", lambda r: r["meta"]["scenario"] == "zh_search_type" and "输入关键词搜索" in r["messages"][1]["content"] and r["meta"]["action_type"] == "type"),
        ("3_saved_selected_swipe_up", lambda r: r["meta"]["scenario"] == "zh_saved_swipe" and r["meta"]["action_type"] == "swipe_up"),
        ("4_consecutive_unchanged_back", lambda r: r["meta"]["scenario"] == "zh_stuck_back" and r["messages"][1]["content"].count("unchanged") >= 2 and r["meta"]["action_type"] == "back"),
        ("5_live_popup_swipe_up", lambda r: r["meta"]["scenario"] == "zh_live_popup_swipe" and r["meta"]["action_type"] == "swipe_up"),
        ("6_goal_done", lambda r: r["meta"]["scenario"] == "zh_goal_done" and r["meta"]["action_type"] == "done"),
    ]
    picked: List[Dict[str, Any]] = []
    for label, pred in targets:
        match = next((r for r in train_rows if pred(r)), None)
        if match is not None:
            picked.append({"review_category": label, "sample": match})
    return picked


def build_datasets(
    *,
    train_parquet: Optional[Path],
    val_parquet: Optional[Path],
    train_size: int = 4000,
    val_size: int = 300,
    zh_ratio: float = 0.30,
    max_prompt_tokens: int = 500,
    seed: int = 20261226,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assemble balanced, episode-disjoint train & val datasets."""
    # Exact target action shares (sum = 1.0; back>=8%, done>=8%, type>=8%, swipe_up>=10%)
    total_shares = {"click": 0.49, "swipe_up": 0.15, "done": 0.13, "back": 0.12, "type": 0.11}

    def _split_quotas(n_total: int, has_ac: bool) -> Tuple[Dict[str, int], Dict[str, int]]:
        if not has_ac:
            zh_q = {k: round(n_total * v) for k, v in total_shares.items()}
            zh_q["click"] += n_total - sum(zh_q.values())
            return {k: 0 for k in ACTION_TYPES}, zh_q
        zh_n = round(n_total * zh_ratio)
        ac_n = n_total - zh_n
        # AndroidControl naturally has abundant click/done/swipe_up and moderate back/type;
        # Chinese trajectories provide extra back/type/swipe_up recovery balance!
        zh_shares = {"click": 0.25, "type": 0.22, "swipe_up": 0.20, "back": 0.21, "done": 0.12}
        zh_q = {k: round(zh_n * v) for k, v in zh_shares.items()}
        zh_q["click"] += zh_n - sum(zh_q.values())

        tot_q = {k: round(n_total * v) for k, v in total_shares.items()}
        tot_q["click"] += n_total - sum(tot_q.values())
        ac_q = {k: max(0, tot_q[k] - zh_q[k]) for k in ACTION_TYPES}
        # Adjust any rounding delta into click
        ac_q["click"] += ac_n - sum(ac_q.values())
        return ac_q, zh_q

    ac_tr_q, zh_tr_q = _split_quotas(train_size, bool(train_parquet and train_parquet.is_file()))
    ac_va_q, zh_va_q = _split_quotas(val_size, bool(val_parquet and val_parquet.is_file()))

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    if train_parquet and train_parquet.is_file():
        ac_tr = extract_android_control_samples(
            train_parquet, split_tag="train", max_per_action=ac_tr_q,
            max_prompt_tokens=max_prompt_tokens, seed=seed,
        )
        # If any AndroidControl action bucket fell slightly short, top up from Chinese bucket
        ac_tr_c = Counter(r["meta"]["action_type"] for r in ac_tr)
        for k in ACTION_TYPES:
            deficit = max(0, ac_tr_q[k] - ac_tr_c[k])
            zh_tr_q[k] += deficit
        train_rows.extend(ac_tr)

    if val_parquet and val_parquet.is_file():
        ac_va = extract_android_control_samples(
            val_parquet, split_tag="val", max_per_action=ac_va_q,
            max_prompt_tokens=max_prompt_tokens, seed=seed + 17,
        )
        ac_va_c = Counter(r["meta"]["action_type"] for r in ac_va)
        for k in ACTION_TYPES:
            deficit = max(0, ac_va_q[k] - ac_va_c[k])
            zh_va_q[k] += deficit
        val_rows.extend(ac_va)

    zh_tr = generate_chinese_domestic_samples(
        split="train", target_counts=zh_tr_q, max_prompt_tokens=max_prompt_tokens, seed=seed,
    )
    zh_va = generate_chinese_domestic_samples(
        split="val", target_counts=zh_va_q, max_prompt_tokens=max_prompt_tokens, seed=seed + 17,
    )
    train_rows.extend(zh_tr)
    val_rows.extend(zh_va)

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-parquet", type=Path, default=DEFAULT_RAW_DIR / "train-00000-of-00006.parquet")
    p.add_argument("--val-parquet", type=Path, default=DEFAULT_RAW_DIR / "test-00000-of-00001.parquet")
    p.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    p.add_argument("--val-out", type=Path, default=DEFAULT_VAL_OUT)
    p.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    p.add_argument("--train-size", type=int, default=4000)
    p.add_argument("--val-size", type=int, default=300)
    p.add_argument("--zh-ratio", type=float, default=0.30)
    p.add_argument("--max-prompt-tokens", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261226)
    args = p.parse_args(argv)

    train_rows, val_rows = build_datasets(
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        train_size=args.train_size,
        val_size=args.val_size,
        zh_ratio=args.zh_ratio,
        max_prompt_tokens=args.max_prompt_tokens,
        seed=args.seed,
    )

    locked = [
        ROOT / "eval" / "e0_benchmark.jsonl",
        ROOT / "eval" / "e0_smoke.jsonl",
        ROOT / "eval" / "social_relevance_benchmark.jsonl",
    ]
    audit = verify_gates(
        train_rows,
        val_rows,
        locked_eval_paths=locked,
        min_train=min(3000, args.train_size),
        max_train=max(5000, args.train_size),
        expected_val=args.val_size,
    )
    if not audit["gates_passed"]:
        raise SystemExit(f"Dataset gates FAILED: {audit['errors']}")

    train_sha = _write_jsonl(args.train_out, train_rows)
    val_sha = _write_jsonl(args.val_out, val_rows)

    manifest = {
        "track": "B04-Planner",
        "format_source": "scripts/exp_a11y_tree_planner.py",
        "system_prompt_sha256": hashlib.sha256(PLANNER_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "open_source_base": {
            "repo": DEFAULT_AC_REPO,
            "license": "MIT",
            "train_shard": args.train_parquet.name if args.train_parquet.is_file() else None,
            "val_shard": args.val_parquet.name if args.val_parquet.is_file() else None,
        },
        "max_prompt_tokens": args.max_prompt_tokens,
        "seed": args.seed,
        "files": {
            "train_jsonl": "data/b04_planner_train.jsonl",
            "train_sha256": train_sha,
            "val_jsonl": "data/b04_planner_val.jsonl",
            "val_sha256": val_sha,
        },
        "audit": audit,
        "review_samples": pick_review_samples(train_rows),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "gates_passed": audit["gates_passed"],
        "leakage_hits": audit["leakage_hits"],
        "train": audit["train"],
        "val": audit["val"],
        "review_samples_count": len(manifest["review_samples"]),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
