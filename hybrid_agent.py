"""Offline Hybrid entry point. No device discovery, live action or network fallback."""
import argparse
from dataclasses import dataclass
import json
from typing import Callable, Optional

from hybrid_intent import Intent, NAVIGATION, Utterance, route
from task_agent import HOME, Observation, Progress, Route, Task, run_task, settings_task
from ui_tree import candidates, foreground_package, parse

CLOCK = "com.android.deskclock"
TABS = {"stopwatch": "秒表", "timer": "计时器"}


@dataclass(frozen=True)
class Click:
    package: str
    label: str
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class AccessibilityBridge:
    # The current Android server supports dump, not click. A future executor
    # must recheck the active window and node identity before ACTION_CLICK.
    dump_xml: Callable[[], Optional[str]]
    click: Callable[[Click], None]
    width: int
    height: int


def run_voice(audio: bytes, transcribe: Callable[[bytes], tuple[str, bool]],
              bridge: Optional[AccessibilityBridge] = None, *, use_llm: bool = False) -> dict:
    """Injected ASR returns (transcript, is_final). Never persist audio or intermediate text."""
    if not isinstance(audio, bytes) or not audio:
        return run(Utterance("", "asr"))
    try:
        text, final = transcribe(audio)
    except (OSError, ValueError, TypeError):
        return dict(source="asr", status="reject", reason="asr_unavailable",
                    goal=None, actions=0, verified=[])
    return run(Utterance(text, "asr", final), bridge, use_llm=use_llm)


def _clock_state(nodes):
    if foreground_package(nodes) == HOME:
        return Observation("home", frozenset({"home"}))
    if foreground_package(nodes) != CLOCK:
        return Observation("unknown", frozenset())
    tabs = [(n, label) for n in nodes if n.area and n.attr.get("package") == CLOCK
            for label in (n.attr.get("text") or n.attr.get("content-desc"),) if label in TABS.values()]
    if not tabs:
        return Observation("unknown", frozenset())
    selected = [label for n, label in tabs if n.flag("selected")]
    facts = {"clock"}
    # Both tabs are visible simultaneously. Only a unique selected tab proves arrival.
    if len(selected) == 1:
        facts.update(goal for goal, label in TABS.items() if label == selected[0])
    return Observation("clock", frozenset(facts))


def _navigation_task(goal: str) -> Task:
    if goal in ("settings", "about", "version"):
        return settings_task(NAVIGATION[goal])
    if goal not in ("clock", *TABS):
        raise ValueError("Not an allowlisted navigation goal")
    steps = [Route("home", "clock", "时钟")]
    if goal in TABS:
        steps.append(Route("clock", goal, TABS[goal]))
    return Task(goal, frozenset({HOME, CLOCK}), tuple(steps), _clock_state)


def _execute(task: Task, bridge: AccessibilityBridge, poll_interval: float) -> Progress:
    latest = []
    attempts = 0

    class Blocked(Exception):
        pass

    def read():
        nonlocal latest
        latest = parse(bridge.dump_xml() or "")
        packages = {n.attr.get("package") for n in latest if n.area and n.attr.get("package")}
        if len(packages) > 1:
            raise Blocked("mixed_window")
        return latest

    def tap(x: int, y: int):
        # run_task has already re-read and fingerprinted the page. Bind its
        # proposal to a unique control in that fresh tree, never expose raw XY.
        nonlocal attempts
        pkg = foreground_package(latest)
        labels = {r.label for r in task.routes if not r.launch_package}
        matches = [(n, label) for n in candidates(latest, bridge.width, bridge.height)
                   if n.attr.get("package") == pkg for label in n.labels() if label in labels]
        hits = [(n, label) for n, label in matches if n.center == (x, y)]
        if len(hits) != 1 or sum(label == hits[0][1] for _, label in matches) != 1:
            raise Blocked("unbound_target")
        node, label = hits[0]
        attempts += 1
        bridge.click(Click(pkg, label, node.bounds))

    try:
        return run_task(task, read, tap, bridge.width, bridge.height, dry_run=False,
                        max_actions=4, max_scrolls=0, max_nav_retries=1,
                        timeout=15, poll_interval=poll_interval)
    except Blocked as exc:
        return Progress(task.goal, reason=str(exc), actions=attempts)


def run(utterance: Utterance, bridge: Optional[AccessibilityBridge] = None, *,
        use_llm: bool = False, poll_interval: float = 0.2) -> dict:
    """Only a finalized, ready navigation goal can read the bridge."""
    intent: Intent = route(utterance, use_llm=use_llm)
    result = dict(source=utterance.source, status=intent.status, goal=intent.goal,
                  reason=intent.reason, actions=0, verified=[])
    if intent.status != "ready" or not intent.goal or bridge is None:
        return result
    progress = _execute(_navigation_task(intent.goal), bridge, poll_interval)
    result.update(status=progress.status, reason=progress.reason, actions=progress.actions,
                  verified=progress.verified, value=progress.value)
    return result


class ClockReplay:
    """Synthetic launcher and clock. XML changes only after a valid control click."""
    def __init__(self):
        self.page = "home"
        self.clicks = []

    def bridge(self):
        return AccessibilityBridge(self.dump_xml, self.click, 1080, 2400)

    def controls(self):
        if self.page == "home":
            return [Click(HOME, "时钟", (50, 300, 250, 500))]
        return [Click(CLOCK, label, (100 + 400 * i, 100, 400 + 400 * i, 240))
                for i, label in enumerate(TABS.values())]

    def dump_xml(self):
        rows = []
        for control in self.controls():
            x, y, right, bottom = control.bounds
            selected = "true" if self.page == control.label else "false"
            rows.append(f'<node package="{control.package}" text="{control.label}" selected="{selected}" '
                        f'clickable="true" enabled="true" bounds="[{x},{y}][{right},{bottom}]"/>')
        return "<hierarchy>" + "".join(rows) + "</hierarchy>"

    def click(self, control):
        if control not in self.controls():
            raise OSError("stale_control")
        self.clicks.append(control)
        self.page = control.label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--instruction", help="Text command")
    source.add_argument("--asr-text", help="Speech transcript, not raw audio")
    parser.add_argument("--partial", action="store_true", help="Unfinished ASR hypothesis")
    parser.add_argument("--replay-clock", action="store_true", help="Use the simulated clock, never ADB")
    parser.add_argument("--use-llm", action="store_true", help="Reserved, closed until C07 approval")
    args = parser.parse_args()
    if args.instruction is not None and args.partial:
        parser.error("--partial requires --asr-text")
    utterance = (Utterance(args.instruction) if args.instruction is not None
                 else Utterance(args.asr_text, "asr", not args.partial))
    bridge = ClockReplay().bridge() if args.replay_clock else None
    result = run(utterance, bridge, use_llm=args.use_llm, poll_interval=0)
    result["mode"] = "offline_clock" if bridge else "parse_only"
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in ("ok", "ready") else 2


if __name__ == "__main__":
    raise SystemExit(main())
