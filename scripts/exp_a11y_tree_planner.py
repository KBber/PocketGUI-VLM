#!/usr/bin/env python3
"""Zero-shot generic A11y numbered UI-tree multi-step planner baseline experiment.

Standalone research script (`scripts/exp_a11y_tree_planner.py`).
Strictly ZERO app-specific hardcoding:
  - No app package whitelists, no app-specific resource IDs, no fixed label whitelists,
    and no hardcoded step scripts.
  - Coordinate-free compact tree pruning: drops disabled/out-of-bounds/empty-container
    nodes, lists ONLY `[id] text | type | state` within a strict <=500-token budget.
  - Hard GBNF grammar locking output to the exact 5 single-step JSON actions:
      click(id) | type(id, text) | swipe_up | back | done
  - Executes via existing `a11y_bridge` (and generic ADBKeyBoard + Enter for `type`).
"""

import argparse
import base64
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import a11y_bridge  # noqa: E402
from llm_client import DEFAULT_BASE_URL, chat, health  # noqa: E402
from ui_tree import Node, adb, foreground_package, parse  # noqa: E402


_CLASS_SHORT = {
    "TextView": "Text",
    "ImageView": "Img",
    "ImageButton": "ImgBtn",
    "Button": "Btn",
    "EditText": "Input",
    "LinearLayout": "Box",
    "RelativeLayout": "Box",
    "FrameLayout": "Box",
    "ViewGroup": "Box",
    "CheckBox": "Chk",
    "Switch": "Sw",
    "RadioButton": "Radio",
    "SeekBar": "Bar",
    "ActionBar$Tab": "Tab",
}


@dataclass
class IndexedElement:
    idx: int
    node: Node
    cls_short: str
    label: str
    primary_label: str
    flags: Tuple[str, ...]
    bounds: Tuple[int, int, int, int]
    interactive: bool


def _clean_text(s: str, limit: int = 24) -> str:
    s = " ".join(str(s or "").split())
    return s[:limit] + ("…" if len(s) > limit else "")


def _is_interactive(n: Node) -> bool:
    cls = n.attr.get("class", "")
    return n.flag("enabled") and n.area > 0 and (
        n.flag("clickable") or n.flag("checkable") or "EditText" in cls
    )


def _has_interactive_ancestor(n: Node) -> bool:
    cur = n.parent
    while cur is not None:
        if _is_interactive(cur):
            return True
        cur = cur.parent
    return False


def _node_flags(n: Node, interactive: bool) -> Tuple[str, ...]:
    flags: List[str] = []
    cls = n.attr.get("class", "")
    if "EditText" in cls:
        flags.append("edit")
    if n.flag("clickable"):
        flags.append("clk")
    if n.flag("checkable"):
        flags.append("chkd" if n.flag("checked") else "chk")
    if n.flag("selected"):
        flags.append("sel")
    if n.flag("focused"):
        flags.append("foc")
    if n.flag("scrollable"):
        flags.append("scr")
    if not interactive:
        flags.append("txt")
    return tuple(flags)


def prune_ui_tree(
    nodes: Sequence[Node],
    width: int,
    height: int,
    max_nodes: int = 40,
) -> List[IndexedElement]:
    """Generic, app-agnostic UI tree pruner returning numbered elements [0]..[N] (no coords in prompt)."""
    kept: List[Tuple[bool, Tuple[int, int, int, int], IndexedElement]] = []
    seen = set()

    for n in nodes:
        if not n.flag("enabled") or n.area <= 0:
            continue
        cx, cy = n.center
        if not (0 <= cx < width and 0 <= cy < height):
            continue

        interactive = _is_interactive(n)
        own_text = (n.attr.get("text") or "").strip()
        own_desc = (n.attr.get("content-desc") or "").strip()
        own_hint = (n.attr.get("hint") or "").strip()

        if interactive:
            raw_labels = n.labels()
            if not raw_labels and own_hint:
                raw_labels = [own_hint]
            primary = raw_labels[0] if raw_labels else ""
            joined = "/".join(raw_labels[:2])
            if not joined and "EditText" not in n.attr.get("class", ""):
                continue
        else:
            own = own_text or own_desc
            if not own or _has_interactive_ancestor(n):
                continue
            primary = own
            joined = own

        label_clean = _clean_text(joined, limit=24)
        sig = (interactive, label_clean, n.bounds)
        if sig in seen:
            continue
        seen.add(sig)

        raw_cls = n.attr.get("class", "").split(".")[-1] or "View"
        cls_short = _CLASS_SHORT.get(raw_cls, raw_cls[:8])
        elem = IndexedElement(
            idx=0,
            node=n,
            cls_short=cls_short,
            label=label_clean,
            primary_label=primary,
            flags=_node_flags(n, interactive),
            bounds=n.bounds,
            interactive=interactive,
        )
        kept.append((interactive, (n.bounds[1], n.bounds[0], n.bounds[3], n.bounds[2]), elem))

    if len(kept) > max_nodes:
        inter = [k for k in kept if k[0]]
        texts = [k for k in kept if not k[0]]
        inter.sort(key=lambda k: k[1])
        texts.sort(key=lambda k: k[1])
        budget_text = max(0, max_nodes - len(inter))
        selected = inter[:max_nodes] + texts[:budget_text]
        selected.sort(key=lambda k: k[1])
    else:
        selected = sorted(kept, key=lambda k: k[1])

    out: List[IndexedElement] = []
    for i, (_, _, elem) in enumerate(selected):
        elem.idx = i
        out.append(elem)
    return out


def format_element_line(el: IndexedElement) -> str:
    """Coordinate-free compact format: `[id] text | type | state`."""
    return f"[{el.idx}] {el.label}|{el.cls_short}|{','.join(el.flags)}"


def estimate_tokens(text: str) -> int:
    """Conservative token estimate calibrated on Qwen2.5 tokenizer for compact CN/ASCII UI trees."""
    return math.ceil(len(text) * 0.72)


def tree_signature(elements: Sequence[IndexedElement], pkg: str) -> str:
    payload = pkg + "|" + "|".join(f"{e.cls_short}:{e.label}:{e.bounds}" for e in elements[:40])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def build_planner_prompt(
    goal: str,
    pkg: str,
    history: Sequence[str],
    elements: Sequence[IndexedElement],
    max_prompt_tokens: int = 500,
) -> Tuple[str, List[IndexedElement]]:
    """Build coordinate-free prompt strictly bounded within `max_prompt_tokens`."""
    hist_str = "; ".join(history[-5:]) if history else "无"
    header = (
        "安卓界面规划。根据目标、历史和编号控件树，输出唯一单步JSON动作：\n"
        '{"action":"click","id":n} | {"action":"type","id":n,"text":"词"}(输入并回车) | '
        '{"action":"swipe_up"} | {"action":"back"} | {"action":"done","result":"结果"}\n'
        f"目标:{goal}\n"
        f"包:{pkg or '?'}\n"
        f"历史:{hist_str}\n"
        "控件:\n"
    )
    footer = "\n动作JSON:"

    kept_elems: List[IndexedElement] = []
    lines: List[str] = []
    base_len = len(header) + len(footer)
    cur_len = base_len

    for el in elements:
        line = format_element_line(el)
        add_len = len(line) + (1 if lines else 0)
        if estimate_tokens("x" * (cur_len + add_len)) > max_prompt_tokens and kept_elems:
            break
        kept_elems.append(el)
        lines.append(line)
        cur_len += add_len

    tree_str = "\n".join(lines) if lines else "(空)"
    return header + tree_str + footer, kept_elems


def build_action_grammar(num_elements: int) -> str:
    """GBNF grammar physically locking output to the 5 valid JSON actions and valid element IDs."""
    if num_elements > 0:
        id_choices = " | ".join(f'"{i}"' for i in range(num_elements))
        click_rule = f'click ::= "{{\\"action\\":\\"click\\",\\"id\\":" validid "}}"'
        type_rule = f'type ::= "{{\\"action\\":\\"type\\",\\"id\\":" validid ",\\"text\\":" string "}}"'
        id_def = f"validid ::= {id_choices}"
        root = "root ::= click | type | swipe | back | done"
    else:
        click_rule = ""
        type_rule = ""
        id_def = ""
        root = "root ::= swipe | back | done"

    parts = [
        root,
        click_rule,
        type_rule,
        'swipe ::= "{\\"action\\":\\"swipe_up\\"}"',
        'back ::= "{\\"action\\":\\"back\\"}"',
        'done ::= "{\\"action\\":\\"done\\",\\"result\\":" string "}"',
        id_def,
        'string ::= "\\"" char* "\\""',
        'char ::= [^"\\\\\\x7f\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt])',
    ]
    return "\n".join(p for p in parts if p)


def parse_action(raw: str, num_elements: int) -> Dict[str, Any]:
    """Parse single-step JSON action."""
    text = (raw or "").strip()
    format_status = "strict_json"
    candidate = text

    obj = None
    try:
        obj = json.loads(candidate)
    except ValueError:
        m_brace = re.search(r"\{[^{}]*\}", text, re.S)
        if not m_brace:
            return {"ok": False, "format_status": "non_json", "error": "format_error:non_json", "action": None}
        format_status = "extra_text_around_json"
        try:
            obj = json.loads(m_brace.group(0))
        except ValueError:
            return {"ok": False, "format_status": format_status, "error": "format_error:invalid_json", "action": None}

    if not isinstance(obj, dict):
        return {"ok": False, "format_status": format_status, "error": "format_error:not_object", "action": None}

    act = obj.get("action")
    if act not in ("click", "type", "swipe_up", "back", "done"):
        return {"ok": False, "format_status": format_status, "error": f"format_error:unknown_action({act!r})", "action": obj}

    if act in ("click", "type"):
        cid = obj.get("id")
        if type(cid) is not int:
            return {"ok": False, "format_status": format_status, "error": f"format_error:invalid_id_type({cid!r})", "action": obj}
        if not (0 <= cid < num_elements):
            return {"ok": False, "format_status": format_status, "error": f"wrong_id:out_of_range({cid},n={num_elements})", "action": obj}
        if act == "type":
            val = obj.get("text")
            if not isinstance(val, str) or not val.strip():
                return {"ok": False, "format_status": format_status, "error": "format_error:missing_type_text", "action": obj}

    return {"ok": True, "format_status": format_status, "error": None, "action": obj}


def _find_adb_keyboard_ime() -> Optional[str]:
    try:
        out = adb("shell", "ime", "list", "-a", "-s", timeout=8).decode("utf-8", "replace")
        for line in out.splitlines():
            s = line.strip()
            if "adbkeyboard" in s.lower():
                return s
    except Exception:
        pass
    return None


def _input_text_generic(text: str, submit_enter: bool = True) -> Tuple[bool, str]:
    """Generic text injection via ADBKeyBoard (Unicode) or ASCII input, plus Enter submit."""
    q = text.strip()
    if not q:
        return False, "empty_text"
    adb_ime = _find_adb_keyboard_ime()
    if adb_ime:
        orig_ime = ""
        try:
            orig_ime = adb("shell", "settings", "get", "secure", "default_input_method", timeout=5).decode("utf-8", "replace").strip()
        except Exception:
            pass
        switched = False
        try:
            if orig_ime != adb_ime:
                adb("shell", "ime", "enable", adb_ime, timeout=8)
                adb("shell", "ime", "set", adb_ime, timeout=8)
                switched = True
                time.sleep(0.4)
            b64 = base64.b64encode(q.encode("utf-8")).decode("ascii")
            adb("shell", "am", "broadcast", "-a", "ADB_CLEAR_TEXT", timeout=8)
            time.sleep(0.15)
            adb("shell", "am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", b64, timeout=8)
            time.sleep(0.3)
        finally:
            if switched and orig_ime and orig_ime != "null":
                try:
                    adb("shell", "ime", "set", orig_ime, timeout=8)
                except Exception:
                    pass
        if submit_enter:
            adb("shell", "input", "keyevent", "66", timeout=8)
        return True, "adb_keyboard_b64+enter" if submit_enter else "adb_keyboard_b64"
    if q.isascii():
        adb("shell", "input", "text", q.replace(" ", "%s"), timeout=8)
        if submit_enter:
            adb("shell", "input", "keyevent", "66", timeout=8)
        return True, "ascii+enter" if submit_enter else "ascii"
    return False, "chinese_input_requires_adbkeyboard"


def execute_action(
    action: Dict[str, Any],
    elements: Sequence[IndexedElement],
    pkg: str,
) -> Dict[str, Any]:
    """Execute one parsed action strictly via generic `a11y_bridge` (zero app hardcoding)."""
    act = action["action"]
    if act == "done":
        return {"ok": True, "detail": f"done({action.get('result', '')})", "result": action.get("result", "")}

    if act == "back":
        res = a11y_bridge.back(package=pkg or None, readback=False)
        return {
            "ok": bool(res.get("ok") and res.get("performed")),
            "detail": f"back:ok={res.get('ok')},chg={res.get('changed')},err={res.get('error')}",
            "bridge": res,
        }

    if act == "swipe_up":
        res = a11y_bridge.scroll(pkg, "forward", readback=False)
        return {
            "ok": bool(res.get("ok") and res.get("performed")),
            "detail": f"swipe_up:ok={res.get('ok')},chg={res.get('changed')},err={res.get('error')}",
            "bridge": res,
        }

    el = elements[action["id"]]
    target_pkg = el.node.attr.get("package") or pkg
    if act == "click":
        res = a11y_bridge.click(target_pkg, el.primary_label, el.bounds, readback=False)
        return {
            "ok": bool(res.get("ok") and res.get("performed")),
            "detail": f"click[{el.idx} '{el.label[:16]}']:ok={res.get('ok')},chg={res.get('changed')},err={res.get('error')}",
            "bridge": res,
        }

    if act == "type":
        res = a11y_bridge.click(target_pkg, el.primary_label, el.bounds, readback=False)
        time.sleep(0.4)
        ok_in, mode = _input_text_generic(action["text"], submit_enter=True)
        return {
            "ok": bool(ok_in),
            "detail": f"type[{el.idx} '{action['text']}']:foc={res.get('ok')},in={ok_in}({mode})",
            "bridge": res,
        }

    return {"ok": False, "detail": f"unsupported_action:{act}"}


def run_task_loop(
    goal: str,
    *,
    base_url: str,
    max_steps: int = 10,
    max_nodes: int = 40,
    max_prompt_tokens: int = 500,
    use_grammar: bool = True,
    width: int = 1080,
    height: int = 2400,
    max_tokens: int = 64,
    timeout: float = 60.0,
    settle_s: float = 1.6,
) -> Dict[str, Any]:
    """Run zero-shot generic A11y numbered tree planner for up to `max_steps` steps."""
    t_start = time.perf_counter()
    history: List[str] = []
    steps_log: List[Dict[str, Any]] = []
    seen_state_actions: Dict[Tuple[str, str], int] = {}
    status = "max_steps_exceeded"
    final_result = ""

    for step in range(1, max_steps + 1):
        xml = a11y_bridge.dump_xml(retries=3, windows="active", fresh=True)
        raw_nodes = parse(xml or "")
        pkg = foreground_package(raw_nodes) or ""
        pruned_all = prune_ui_tree(raw_nodes, width, height, max_nodes=max_nodes)
        prompt, elements = build_planner_prompt(
            goal, pkg, history, pruned_all, max_prompt_tokens=max_prompt_tokens
        )
        sig_before = tree_signature(elements, pkg)
        est_tok = estimate_tokens(prompt)
        grammar = build_action_grammar(len(elements)) if use_grammar else None

        t0 = time.perf_counter()
        raw_out = ""
        timings: Dict[str, Any] = {}
        llm_err: Optional[str] = None
        try:
            raw_out, timings, _ = chat(
                messages=[{"role": "user", "content": prompt}],
                grammar=grammar,
                max_tokens=max_tokens,
                temperature=0.0,
                cache_prompt=False,
                base_url=base_url,
                timeout=timeout,
            )
        except Exception as exc:
            llm_err = f"{type(exc).__name__}:{exc}"
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        parsed = (
            {"ok": False, "format_status": "llm_error", "error": llm_err, "action": None}
            if llm_err
            else parse_action(raw_out, len(elements))
        )

        exec_res: Dict[str, Any] = {"ok": False, "detail": "not_executed"}
        root_cause = "ok"
        sig_after = sig_before

        if not parsed["ok"]:
            root_cause = str(parsed["error"])
            history.append(f"{step}:err({root_cause[:18]})")
        else:
            act = parsed["action"]
            act_key = json.dumps(act, ensure_ascii=False, sort_keys=True)
            repeat_cnt = seen_state_actions.get((sig_before, act_key), 0) + 1
            seen_state_actions[(sig_before, act_key)] = repeat_cnt

            try:
                exec_res = execute_action(act, elements, pkg)
            except Exception as exc:
                exec_res = {"ok": False, "detail": f"exec_exception:{type(exc).__name__}:{exc}"}

            if act["action"] == "done":
                status = "done"
                final_result = str(act.get("result", ""))
                history.append(f"{step}:done")
            else:
                time.sleep(settle_s)
                after_nodes = parse(a11y_bridge.dump_xml(retries=2, windows="active", fresh=True) or "")
                after_pkg = foreground_package(after_nodes) or ""
                after_elems = prune_ui_tree(after_nodes, width, height, max_nodes=max_nodes)
                sig_after = tree_signature(after_elems, after_pkg)
                ui_changed = sig_after != sig_before

                if repeat_cnt >= 2:
                    root_cause = "loop_repeated_action"
                elif not exec_res["ok"]:
                    root_cause = f"exec_failed:{exec_res['detail']}"
                elif not ui_changed:
                    root_cause = "no_ui_change"

                short_act = (
                    f"click({act['id']}:{elements[act['id']].label[:8]})"
                    if act["action"] == "click"
                    else (f"type({act['id']},{act['text'][:8]})" if act["action"] == "type" else act["action"])
                )
                hist_tag = "ok" if (exec_res["ok"] and ui_changed) else ("no_chg" if exec_res["ok"] else "fail")
                history.append(f"{step}:{short_act}->{hist_tag}")

        step_rec = {
            "step": step,
            "pkg": pkg,
            "raw_node_count": len(raw_nodes),
            "pruned_node_count": len(elements),
            "prompt_chars": len(prompt),
            "est_tokens": est_tok,
            "actual_prompt_tokens": timings.get("prompt_n"),
            "actual_decode_tokens": timings.get("predicted_n"),
            "wall_ms": wall_ms,
            "prompt_ms": round(float(timings["prompt_ms"]), 1) if isinstance(timings.get("prompt_ms"), (int, float)) else None,
            "decode_ms": round(float(timings["predicted_ms"]), 1) if isinstance(timings.get("predicted_ms"), (int, float)) else None,
            "raw_output": raw_out,
            "format_status": parsed["format_status"],
            "parsed_action": parsed["action"],
            "exec_ok": exec_res["ok"],
            "exec_detail": exec_res["detail"],
            "ui_changed": sig_after != sig_before,
            "root_cause": root_cause,
        }
        steps_log.append(step_rec)
        print(
            f"[Step {step:2d}/{max_steps}] pkg={pkg} nodes={len(raw_nodes)}->{len(elements)} "
            f"tok~{est_tok}(real={timings.get('prompt_n')}) {wall_ms:.0f}ms | "
            f"raw={raw_out.strip()[:70]!r} | exec={exec_res['detail'][:55]} | cause={root_cause}",
            flush=True,
        )
        if status == "done":
            break

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    return {
        "goal": goal,
        "status": status,
        "final_result": final_result,
        "steps_taken": len(steps_log),
        "max_steps": max_steps,
        "max_prompt_tokens": max_prompt_tokens,
        "use_grammar": use_grammar,
        "total_ms": total_ms,
        "steps": steps_log,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goal", required=True, help="Natural language task goal")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Local llama-server URL")
    p.add_argument("--max-steps", type=int, default=10, help="Max planning steps")
    p.add_argument("--max-nodes", type=int, default=40, help="Max pruned UI elements per step")
    p.add_argument("--max-prompt-tokens", type=int, default=500, help="Token budget ceiling for prompt")
    p.add_argument("--no-grammar", action="store_true", help="Disable GBNF action grammar")
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=2400)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--settle-s", type=float, default=1.6)
    p.add_argument("--dump-only", action="store_true", help="Dump and prune current screen once without calling LLM")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path for step log")
    args = p.parse_args(argv)

    if args.dump_only:
        xml = a11y_bridge.dump_xml(retries=2, windows="active", fresh=True)
        raw_nodes = parse(xml or "")
        pkg = foreground_package(raw_nodes) or ""
        pruned_all = prune_ui_tree(raw_nodes, args.width, args.height, max_nodes=args.max_nodes)
        prompt, kept = build_planner_prompt(
            args.goal, pkg, [], pruned_all, max_prompt_tokens=args.max_prompt_tokens
        )
        print(f"pkg={pkg} raw={len(raw_nodes)} pruned={len(kept)}/{len(pruned_all)} chars={len(prompt)} est_tokens={estimate_tokens(prompt)}")
        print(prompt)
        return 0

    ok, msg = health(args.base_url)
    if not ok:
        raise SystemExit(f"llama-server unavailable at {args.base_url}: {msg}")

    report = run_task_loop(
        args.goal,
        base_url=args.base_url,
        max_steps=args.max_steps,
        max_nodes=args.max_nodes,
        max_prompt_tokens=args.max_prompt_tokens,
        use_grammar=not args.no_grammar,
        width=args.width,
        height=args.height,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        settle_s=args.settle_s,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "goal": report["goal"],
        "status": report["status"],
        "final_result": report["final_result"],
        "steps_taken": report["steps_taken"],
        "total_ms": report["total_ms"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
