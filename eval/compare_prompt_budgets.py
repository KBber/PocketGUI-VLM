#!/usr/bin/env python3
"""Compare prompt budgets and history lengths on captured screens. Offline, no model.

For every screen and every (budget, history steps) pair this builds the real planner prompt and
checks which important controls are still in it: result cards, search, the "my device" row, text
fields and bookmarks. The recommended pair is the cheapest one that
  - keeps at least one result card on every results screen, and
  - keeps every important control that the reference (largest budget, longest history) keeps, and
  - is not exceeded by the system prompt, goal and history alone (`over`: screens where it is).

The table has counts only. --out also lists the failing screens as file:line, so that you can look
them up locally. Neither has screen text, app names or episode ids.

    python3 eval/compare_prompt_budgets.py captures_train.jsonl captures_heldout.jsonl
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a11y_executor import favorite_state  # noqa: E402
from scripts import build_b04_planner_data as bd  # noqa: E402
from scripts.exp_a11y_tree_planner import (  # noqa: E402
    PROMPT_MODES, IndexedElement, build_planner_messages, estimate_tokens, prune_ui_tree, resolve_system_prompt,
)
from ui_tree import foreground_package, parse

GOAL = "打开示例视频，搜索“端侧大模型”，浏览相关内容并收藏后结束"
# The longest kind of history a run builds up, newest last.
HISTORY = (
    "1:click(12:示例视频)->changed", "2:click(13:搜索)->changed", '3:type(0,"端侧大模型")->changed',
    "4:click(10:端侧大模型)->changed", "5:click(11:端侧大模型部署实录)->error(stale_control)",
)
Config = Tuple[int, int]


def important_controls(
    elements: Sequence[IndexedElement], kind: str, scenario: str, width: int, height: int,
) -> Dict[str, List[int]]:
    """{role: positions in `elements`} of the controls a task may need on this screen."""
    buttons = [e for e in elements if e.clickable and not e.editable]
    field, empty, typing = bd._search_field_state(elements, scenario, height)
    searched = field is not None and not empty and not typing  # as the dataset builder decides it
    roles = {
        "search": [e for e in buttons if bd._SEARCH_LABEL.fullmatch(e.label.strip())],
        "my_device": [e for e in buttons if kind == "settings" and e.label.split("/")[0].strip() in bd._ABOUT_PHONE],
        "bookmark": [e for e in buttons if favorite_state(e.node) != "unknown"],
        "text_field": [e for e in elements if e.editable],
        "result_card": bd._content_cards(buttons, width, height)
        if kind == "content" and (searched or bd._looks_like_results(buttons, scenario, height)) else [],
    }
    return {role: [e.idx for e in found] for role, found in roles.items() if found}


def load_screens(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    screens = []
    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            where = f"{path.name}:{line_no}"
            if row.get("schema_version") != bd.REAL_TREE_SCHEMA_VERSION or row.get("sanitized") is not True:
                raise ValueError(f"{where} is not a sanitized {bd.REAL_TREE_SCHEMA_VERSION} record")
            nodes = parse(row["raw_xml"]) if row.get("raw_xml") else bd._build_node_list(
                row.get("nodes") or [], str(row.get("pkg", "")))
            width, height = (int(v) for v in row.get("screen_size") or (1080, 2400))
            pkg = str(row.get("pkg") or "").strip() or foreground_package(nodes) or ""
            scenario = str(row.get("scenario") or "")
            elements = prune_ui_tree(nodes, width, height, max_nodes=48)
            kind = bd._screen_kind(pkg, scenario)
            roles = important_controls(elements, kind, scenario, width, height)
            screens.append({
                "where": where, "pkg": pkg, "elements": elements, "roles": roles,
                "kind": "results" if "result_card" in roles else kind,
            })
    return screens


def measure(screen: Dict[str, Any], config: Config, system_prompt: str) -> Dict[str, Any]:
    budget, steps = config
    messages, kept = build_planner_messages(
        GOAL, screen["pkg"], HISTORY, screen["elements"], max_prompt_tokens=budget,
        system_prompt=system_prompt, history_steps=steps)
    kept_nodes = {id(e.node) for e in kept}
    elements, user = screen["elements"], messages[1]["content"]
    return {
        "controls": len(kept),
        "kept": {role: {i for i in ids if id(elements[i].node) in kept_nodes} for role, ids in screen["roles"].items()},
        "tokens": estimate_tokens(system_prompt + "\n" + user),
        # What a cached prompt still has to process: everything after the goal line.
        "after_goal": estimate_tokens(user.split("\n", 1)[1]),
    }


def compare(screens: Sequence[Dict[str, Any]], configs: Sequence[Config], prompt_mode: str = "compact") -> Dict[str, Any]:
    system_prompt = resolve_system_prompt(prompt_mode)
    configs = sorted(set(configs), reverse=True)
    reference = (max(b for b, _ in configs), max(s for _, s in configs))
    base = [measure(s, reference, system_prompt) for s in screens]
    rows = []
    for config in configs:
        got = [measure(s, config, system_prompt) for s in screens]
        cards = [len(g["kept"]["result_card"]) for g in got if "result_card" in g["kept"]]
        # Cards have their own rule: at least one. Losing the third card is fine.
        lost: Dict[str, List[str]] = {}
        for screen, g, b in zip(screens, got, base):
            for role, ids in b["kept"].items():
                if role != "result_card" and ids - g["kept"][role]:
                    lost.setdefault(role, []).append(screen["where"])
        no_card = [s["where"] for s, g in zip(screens, got) if "result_card" in g["kept"] and not g["kept"]["result_card"]]
        over = sum(g["tokens"] > config[0] for g in got)
        rows.append({
            "budget": config[0], "history_steps": config[1], "ok": bool(cards) and not no_card and not lost and not over,
            "over_budget": over,
            "results_screens": len(cards), "results_screens_with_card": sum(c > 0 for c in cards), "cards_kept": cards,
            "lost_controls": {role: len(v) for role, v in lost.items()},
            "failing_screens": {**lost, **({"result_card": no_card} if no_card else {})},
            "controls_mean": round(statistics.fmean(g["controls"] for g in got), 1),
            "tokens_max": max(g["tokens"] for g in got),
            "after_goal_mean": round(statistics.fmean(g["after_goal"] for g in got), 1),
        })
    passing = [r for r in rows if r["ok"]]
    # Cheapest first, then the smaller budget, then the longer history.
    best = min(passing, key=lambda r: (r["after_goal_mean"], r["budget"], -r["history_steps"]), default=None)
    kinds: Dict[str, int] = {}
    for s in screens:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    return {
        "screens": len(screens), "screen_kinds": dict(sorted(kinds.items())), "prompt_mode": prompt_mode,
        "reference": {"budget": reference[0], "history_steps": reference[1]}, "configs": rows,
        "recommended": {k: best[k] for k in ("budget", "history_steps")} if best else None,
    }


def render(report: Dict[str, Any]) -> str:
    kinds = ", ".join(f"{k} {n}" for k, n in report["screen_kinds"].items())
    out = [f"{report['screens']} screens ({kinds}), prompt {report['prompt_mode']}", "",
           "budget  steps  ok   results with card  cards kept     lost controls         controls  max tok  over  after goal"]
    for r in report["configs"]:
        lost = ", ".join(f"{k} x{n}" for k, n in r["lost_controls"].items()) or "-"
        with_card = f"{r['results_screens_with_card']}/{r['results_screens']}"
        cards = ",".join(map(str, r["cards_kept"])) or "-"
        out.append(f"{r['budget']:>6}  {r['history_steps']:>5}  {'yes' if r['ok'] else 'no ':<3}  {with_card:<17}  {cards:<13}  "
                   f"{lost:<20}  {r['controls_mean']:>8}  {r['tokens_max']:>7}  {r['over_budget']:>4}  {r['after_goal_mean']:>10}")
    best = report["recommended"]
    out.append("")
    if best:
        out.append(f"Recommended: --max-prompt-tokens {best['budget']} --history-steps {best['history_steps']}")
    elif not report["screen_kinds"].get("results"):
        out.append("No recommendation: no results screen with cards was found, so the main rule was not tested.")
    else:
        out.append("No recommendation: no combination passes. Keep the largest budget and fix pruning first.")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("captures", nargs="+", type=Path, help="real_tree_v1 JSONL files")
    p.add_argument("--budgets", nargs="+", type=int, default=[192, 320, 350, 375, 400])
    p.add_argument("--history-steps", nargs="+", type=int, default=[5, 4, 3], choices=range(1, len(HISTORY) + 1))
    p.add_argument("--prompt-mode", choices=tuple(PROMPT_MODES), default="compact")
    p.add_argument("--out", type=Path, default=None, help="Also write the report as JSON")
    args = p.parse_args(argv)
    screens = load_screens(args.captures)
    if not screens:
        p.error("no screens in the given files")
    report = compare(screens, [(b, s) for b in args.budgets for s in args.history_steps], args.prompt_mode)
    print(render(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["recommended"] else 1


if __name__ == "__main__":
    sys.exit(main())
