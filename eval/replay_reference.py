#!/usr/bin/env python3
"""Show logged screens to another model and compare its choice with the planner's.

Nothing is executed on a phone. Each logged step becomes one frame, shown in up to two views:
  kept  exactly the controls the planner saw
  all   every candidate, including those the token budget dropped
Reading the result for a step the planner got wrong:
  kept right              the prompt was sufficient, so the planner's decision was the problem
  kept wrong, all right   the budget removed what was needed
  both wrong              the screen text is not enough, the goal is unclear, or the label is wrong

Input is a run report (--out of scripts/exp_a11y_tree_planner.py), a --steps-jsonl file, or the older
live_results_prompts.json. Frames are sanitized, so a prompt can differ from the live one where a
label was redacted; `redacted` counts those labels.

    # 1. write the prompts and an answer sheet to fill in; no model is called
    python3 eval/replay_reference.py runs/*.json --prompts-out prompts.jsonl --gold-template gold.jsonl
    # 2. ask a model behind any OpenAI-compatible endpoint; the key is read from the environment
    REPLAY_API_KEY=... python3 eval/replay_reference.py runs/*.json --gold gold.jsonl \\
        --base-url https://host --model NAME --out reference.jsonl
    # 3. the phone planner on the same frames, for a like-for-like baseline
    python3 eval/replay_reference.py runs/*.json --gold gold.jsonl --base-url http://127.0.0.1:8080 --grammar

The frames hold visible screen text. Step 2 sends them to whatever host you name.

A gold line lists every acceptable answer, by label because ids differ between views:
    {"run_id": "t2-q2-r01", "step": 6, "accept": [{"action": "click", "label": "2027年端侧视觉模型"}]}
Optional keys: `label_exact` instead of `label`; `text` for the text of a `type`; and `"view": "kept"`
for an answer that is only right when the better control is not shown. Lines with an empty `accept`
are not scored. Add "config" when two groups of runs reuse the same run ids.
"""

import argparse
import collections
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_a11y_tree_planner import (  # noqa: E402
    PROMPT_MODES, IndexedElement, build_action_grammar, parse_action, render_user_prompt, resolve_system_prompt,
)
from ui_tree import Node  # noqa: E402

VIEWS = ("kept", "all")
_OLD_LINE = re.compile(r"p=(\d) h=\d+ \[\d+\] (.*)\|([^|]*)\|([^|]*)")
_PROMPT_LINE = re.compile(r"\[(\d+)\] (.*)\|([^|]*)\|([^|]*)")


def _element(idx: int, label: str, cls: str, flags: str, priority: int = 0) -> IndexedElement:
    have = tuple(f for f in flags.split(",") if f)
    return IndexedElement(
        idx=idx, node=Node({}, (0, 0, 0, 0)), cls_short=cls, label=label, primary_label=label, flags=have,
        bounds=(0, 0, 0, 0), clickable="clk" in have, editable="edt" in have, priority=priority, pkg="")


def _from_step(step: Dict[str, Any], mode: str, history_steps: int) -> Optional[Dict[str, Any]]:
    frame = step.get("frame")
    if not frame or "elements" not in frame:
        return None
    rows = frame["elements"]
    seen = sorted((r for r in rows if r["id"] is not None), key=lambda r: r["id"])
    return {
        "config": step.get("config") or "", "run_id": step["run_id"], "step": step["step"],
        "goal": frame["goal"], "pkg": frame["pkg"],
        "mode": mode, "history": frame["history"][-history_steps:], "planner": step.get("parsed_action"),
        "redacted": sum(r["label"] == "[redacted]" for r in rows),
        "views": {
            "kept": [_element(i, r["label"], r["type"], r["flags"]) for i, r in enumerate(seen)],
            "all": [_element(i, r["label"], r["type"], r["flags"]) for i, r in enumerate(rows)],
        },
    }


def _from_saved_prompt(row: Dict[str, Any]) -> Dict[str, Any]:
    prompt = row["prompt_at_400_h5"]
    field = {k: re.search(rf"^{k}:(.*)$", prompt, re.M).group(1) for k in ("目标", "包", "历史")}
    lines = [_OLD_LINE.fullmatch(ln).groups() for ln in row["all_pruned_lines"]]
    kept = [m.groups() for m in map(_PROMPT_LINE.fullmatch, prompt.splitlines()) if m]
    return {
        "config": "", "run_id": row["run_id"], "step": row["step"], "goal": field["目标"], "pkg": field["包"],
        "mode": "compact", "history": [] if field["历史"] == "无" else field["历史"].split("; "),
        "planner": None, "redacted": sum(ln[1] == "[redacted]" for ln in lines),
        "views": {
            "kept": [_element(int(i), label, cls, flags) for i, label, cls, flags in kept],
            "all": [_element(i, label, cls, flags, int(p)) for i, (p, label, cls, flags) in enumerate(lines)],
        },
    }


def load_frames(paths: Sequence[Path], prompt_mode: str = "compact", history_steps: int = 3) -> Tuple[List[Dict], int]:
    """(frames, number of steps without a usable screen)."""
    frames, skipped = [], 0
    for path in paths:
        text = path.read_text(encoding="utf-8-sig")
        try:
            data = json.loads(text)
        except ValueError:  # one step per line; these do not record the prompt settings
            data = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        if isinstance(data, dict):
            mode = data.get("prompt_mode", prompt_mode)
            steps = data.get("history_steps", history_steps)
            data = data.get("steps", [data])
        else:
            mode, steps = prompt_mode, history_steps
        for row in data:
            frame = _from_saved_prompt(row) if "all_pruned_lines" in row else _from_step(row, mode, steps)
            if frame is None:
                skipped += 1
            else:
                frames.append(frame)
    return frames, skipped


def messages_for(frame: Dict[str, Any], view: str, system: Optional[str] = None) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system or resolve_system_prompt(frame["mode"])},
        {"role": "user", "content": render_user_prompt(
            frame["goal"], frame["pkg"], frame["history"], frame["views"][view])},
    ]


def describe(action: Optional[Dict[str, Any]], elements: Sequence[IndexedElement]) -> Dict[str, Any]:
    """The action with its target's label instead of an id, so that views can be compared."""
    if not action:
        return {"action": None}
    out = {k: action[k] for k in ("action", "text", "result") if k in action}
    if isinstance(action.get("id"), int) and 0 <= action["id"] < len(elements):
        out["label"] = elements[action["id"]].label
    return out


def is_accepted(got: Dict[str, Any], accept: Sequence[Dict[str, Any]], view: str) -> bool:
    for want in accept:
        if (
            want.get("view", view) == view
            and want["action"] == got["action"]
            and want.get("label", "") in got.get("label", "")
            and want.get("label_exact", got.get("label")) == got.get("label")
            and want.get("text", got.get("text")) == got.get("text")
        ):
            return True
    return False


def verdict(kept_ok: Optional[bool], all_ok: Optional[bool]) -> str:
    if kept_ok is None or all_ok is None:
        return "not_scored"
    if kept_ok:
        return "prompt_sufficient"
    return "budget_removed_it" if all_ok else "screen_or_goal_insufficient"


def ask(base_url: str, model: str, messages: List[Dict[str, str]], *, grammar: Optional[str] = None,
        max_tokens: int = 1024, temperature: Optional[float] = 0.0, timeout: float = 120.0, tries: int = 3) -> str:
    body: Dict[str, Any] = {"messages": messages, "max_tokens": max_tokens}
    if model:
        body["model"] = model
    if temperature is not None:
        body["temperature"] = temperature
    if grammar:
        body["grammar"] = grammar
    headers = {"Content-Type": "application/json"}
    if os.environ.get("REPLAY_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["REPLAY_API_KEY"]
    url = base_url.rstrip("/") + "/v1/chat/completions"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(url, json.dumps(body).encode("utf-8"), headers), timeout=timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429) and exc.code < 500 or attempt + 1 == tries:
                raise
        except OSError:
            if attempt + 1 == tries:
                raise
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def match_gold(path: Optional[Path], frames: Sequence[Dict[str, Any]]) -> List[Optional[List[Dict[str, Any]]]]:
    """The accepted answers of each frame, or None. Refuses a line that fits frames of two groups."""
    rows = [] if path is None else [
        json.loads(ln) for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    found: List[Optional[List[Dict[str, Any]]]] = [None] * len(frames)
    for row in rows:
        hits = [i for i, f in enumerate(frames) if (f["run_id"], f["step"]) == (row["run_id"], row["step"])
                and row.get("config", f["config"]) == f["config"]]
        if len(hits) > 1:
            raise ValueError(f"{row['run_id']} step {row['step']} is in {len(hits)} groups; add \"config\" to the line")
        if hits and row["accept"]:
            found[hits[0]] = row["accept"]
    return found


def _write(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    p.add_argument("--prompt-mode", choices=tuple(PROMPT_MODES), default="compact", help="For --steps-jsonl input only")
    p.add_argument("--history-steps", type=int, default=3, help="For --steps-jsonl input only")
    p.add_argument("--gold", type=Path, help="Accepted answers, one JSON object per line")
    p.add_argument("--only-gold", action="store_true", help="Use only the steps that have accepted answers")
    p.add_argument("--gold-template", type=Path, help="Write an answer sheet to fill in (must not exist)")
    p.add_argument("--prompts-out", type=Path, help="Write the exact prompts as JSONL")
    p.add_argument("--system", help="Try this system prompt instead of the one the run used")
    p.add_argument("--base-url", help="OpenAI-compatible server. Without it no model is called")
    p.add_argument("--model", default="")
    p.add_argument("--grammar", action="store_true", help="Send the action grammar (llama-server only)")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--no-temperature", action="store_true", help="For models that reject the temperature field")
    p.add_argument("--out", type=Path, help="Write every answer as JSONL")
    args = p.parse_args(argv)

    frames, skipped = load_frames(args.inputs, args.prompt_mode, args.history_steps)
    try:
        gold = match_gold(args.gold, frames)
    except ValueError as exc:
        p.error(str(exc))
    print(f"{len(frames)} frames, {skipped} steps without a logged screen, "
          f"{sum(g is not None for g in gold)} with accepted answers")
    if args.only_gold:
        frames, gold = [f for f, g in zip(frames, gold) if g], [g for g in gold if g]
    if not frames:
        return 1
    if args.gold_template:
        if args.gold_template.exists():
            p.error(f"{args.gold_template} exists; it may hold your labels")
        _write(args.gold_template, [
            {"config": f["config"], "run_id": f["run_id"], "step": f["step"], "goal": f["goal"],
             "shown": [e.label for e in f["views"]["kept"]],
             "dropped": [e.label for e in f["views"]["all"] if e.label not in {k.label for k in f["views"]["kept"]}],
             "planner": describe(f["planner"], f["views"]["kept"]), "accept": []} for f in frames])
    if args.prompts_out:
        _write(args.prompts_out, [
            {"config": f["config"], "run_id": f["run_id"], "step": f["step"], "view": v, "redacted": f["redacted"],
             "messages": messages_for(f, v, args.system)} for f in frames for v in args.views])
    if not args.base_url:
        return 0

    answers, tally = [], collections.Counter()
    for f, accept in zip(frames, gold):
        ok: Dict[str, Optional[bool]] = {}
        for view in args.views:
            elements = f["views"][view]
            raw = ask(args.base_url, args.model, messages_for(f, view, args.system), max_tokens=args.max_tokens,
                      grammar=build_action_grammar(elements) if args.grammar else None,
                      temperature=None if args.no_temperature else 0.0)
            parsed = parse_action(raw, elements)
            got = describe(parsed["action"] if parsed["ok"] else None, elements)
            ok[view] = None if accept is None else is_accepted(got, accept, view)
            answers.append({"config": f["config"], "run_id": f["run_id"], "step": f["step"], "view": view, "answer": got,
                            "accepted": ok[view], "error": parsed["error"] if not parsed["ok"] else "", "raw": raw})
            print(f"{f['config']} {f['run_id']} s{f['step']:02d} {view:<4} {json.dumps(got, ensure_ascii=False)} accepted={ok[view]}")
            if ok[view] is not None:
                tally[view, ok[view]] += 1
        if set(args.views) == set(VIEWS):
            tally[verdict(ok["kept"], ok["all"])] += 1
    for view in args.views:
        if tally[view, True] + tally[view, False]:
            print(f"{view}: {tally[view, True]}/{tally[view, True] + tally[view, False]} accepted")
    print(", ".join(f"{k} {n}" for k, n in tally.items() if isinstance(k, str)))
    if args.out:
        _write(args.out, answers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
