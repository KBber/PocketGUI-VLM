"""Offline-default Hybrid entry point, with opt-in live `a11y_bridge` v0.2.x and C07-gated TextRouter."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Callable, Optional

from asr_adapter import ASRSession, Transcript, no_action, recognize_file
from voice_control import SocialControl
from hybrid_intent import (
    C07GateError,
    Intent,
    NAVIGATION,
    TextRouter,
    Utterance,
    make_c07_http_router,
    route,
)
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
    # Active-window reader + identity-checked native executor (no raw XY / ADB input fallback).
    dump_xml: Callable[[], Optional[str]]
    click: Callable[[Click], None]
    width: int
    height: int
    scroll: Optional[Callable[[str, tuple[int, int, int, int]], None]] = None
    back: Optional[Callable[[str], None]] = None


def live_a11y_bridge(width: int = 1080, height: int = 2400) -> AccessibilityBridge:
    """Bind `AccessibilityBridge` to live `a11y_bridge` v0.2.x (dump + identity-checked click/scroll/back)."""
    import a11y_bridge
    from a11y_executor import dispatch_a11y_result

    def _dump() -> Optional[str]:
        return a11y_bridge.dump_xml(retries=2, windows="active", fresh=True)

    def _click(control: Click) -> None:
        res = a11y_bridge.click(control.package, control.label, control.bounds, readback=False)
        dispatch_a11y_result(res)

    def _scroll(pkg: str, bounds: tuple[int, int, int, int]) -> None:
        res = a11y_bridge.scroll(pkg, "forward", bounds=bounds, readback=False)
        dispatch_a11y_result(res)

    def _back(pkg: str) -> None:
        res = a11y_bridge.back(package=pkg, readback=False)
        dispatch_a11y_result(res)

    return AccessibilityBridge(_dump, _click, width, height, scroll=_scroll, back=_back)


def run_voice(audio: bytes, transcribe: Callable[[bytes], tuple[str, bool]],
              bridge: Optional[AccessibilityBridge] = None, *, use_llm: bool = False,
              router: Optional[TextRouter] = None, social_executor=None,
              control=None) -> dict:
    """Injected ASR returns (transcript, is_final). Never persist audio or intermediate text."""
    if not isinstance(audio, bytes) or not audio:
        return no_action("clarify", "empty")
    try:
        text, final = transcribe(audio)
    except (OSError, ValueError, TypeError):
        return dict(source="asr", status="reject", reason="asr_unavailable",
                    goal=None, actions=0, verified=[])
    session = ASRSession(lambda value: run(Utterance(value, "asr"), bridge, use_llm=use_llm, router=router,
                                           social_executor=social_executor, control=control))
    return session.push(Transcript(text, final))


def _miui_tab(node):
    while node is not None:
        if node.attr.get("resource-id") == CLOCK + ":id/miuix_bottom_navigation_bar":
            return True
        node = node.parent
    return False


def _clock_state(nodes):
    if foreground_package(nodes) == HOME:
        return Observation("home", frozenset({"home"}))
    if foreground_package(nodes) != CLOCK:
        return Observation("unknown", frozenset())
    tabs = [(n, label) for n in nodes if n.area and n.attr.get("package") == CLOCK
            for label in (n.attr.get("text") or n.attr.get("content-desc"),) if label in TABS.values()]
    # MIUI mirrors selection on both the tab and its child. Count only the
    # navigation label view, never a page title or a timer start control.
    if any(n.attr.get("resource-id") == CLOCK + ":id/miuix_bottom_navigation_bar" for n in nodes):
        tabs = [(n, n.attr.get("text")) for n in nodes if n.area and _miui_tab(n)
                and n.attr.get("resource-id") == CLOCK + ":id/miuix_navigation_bar_item_label_view"
                and n.attr.get("package") == CLOCK]
        if not any(label == "秒表" for _, label in tabs):
            return Observation("unknown", frozenset())
        tabs = [(n, "计时器" if label == "计时" else label) for n, label in tabs]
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
    if goal == "timer":
        steps.append(Route("clock", goal, "计时"))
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
        if label == "计时" and (pkg != CLOCK or not _miui_tab(node)):
            raise Blocked("unbound_target")
        attempts += 1
        try:
            bridge.click(Click(pkg, label, node.bounds))
        except RuntimeError as exc:
            raise Blocked(str(exc)) from exc

    def do_scroll(bounds: tuple[int, int, int, int]):
        if bridge.scroll is None:
            raise Blocked("scroll_unavailable")
        pkg = foreground_package(latest)
        try:
            bridge.scroll(pkg, bounds)
        except RuntimeError as exc:
            raise Blocked(str(exc)) from exc

    def do_back():
        if bridge.back is None:
            raise Blocked("back_unavailable")
        pkg = foreground_package(latest)
        try:
            bridge.back(pkg)
        except RuntimeError as exc:
            raise Blocked(str(exc)) from exc

    try:
        return run_task(task, read, tap, bridge.width, bridge.height, dry_run=False,
                        scroll=do_scroll if bridge.scroll is not None else None,
                        back=do_back if bridge.back is not None else None,
                        max_actions=5 if bridge.scroll is not None else 4,
                        # Scrolling the launcher or clock pager may switch tabs unrelated to the goal.
                        max_scrolls=2 if bridge.scroll is not None and CLOCK not in task.packages else 0,
                        max_nav_retries=1,
                        timeout=20 if bridge.scroll is not None else 15,
                        poll_interval=poll_interval)
    except Blocked as exc:
        return Progress(task.goal, reason=str(exc), actions=attempts)


def run(utterance: Utterance, bridge: Optional[AccessibilityBridge] = None, *,
        use_llm: bool = False, poll_interval: float = 0.2,
        router: Optional[TextRouter] = None, social_executor=None,
        control: Optional[SocialControl] = None) -> dict:
    """Only finalized, ready plans may reach their designated executor."""
    if utterance.final is not True:
        return no_action("pending", "await_final")
    intent: Intent = route(utterance, use_llm=use_llm, router=router)
    result = dict(source=utterance.source, status=intent.status, goal=intent.goal,
                  reason=intent.reason, actions=0, verified=[])
    if intent.status == "ready" and intent.social is not None:
        result["plan"] = asdict(intent.social)
        if social_executor is not None:
            latch = control or SocialControl()
            with latch.lock:
                if latch.stopped.is_set():
                    return dict(result, status="cancelled", reason="cancelled")
                if latch.accept(utterance) != "running":
                    return dict(result, status="reject", reason="task_not_started")
                ticket = latch.claim(latch.version)
                if ticket is None:
                    return dict(result, status="cancelled", reason="task_superseded")
            try:
                result.update(social_executor(intent.social, cancelled=ticket))
            finally:
                if not latch.finish(ticket):
                    result.update(status="cancelled", reason="task_superseded")
        return result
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
    source.add_argument("--mic", action="store_true", help="Local continuous social voice input (Ctrl+C to stop)")
    source.add_argument("--instruction", help="Text command")
    source.add_argument("--asr-text", help="Speech transcript, not raw audio")
    source.add_argument("--audio-file", type=Path, help="Local mono 16 kHz PCM16 WAV, up to 30 seconds")
    parser.add_argument("--asr-provider", choices=("local", "cartesia"), default="local",
                        help="cartesia streams the selected mic or WAV to Cartesia, parse only by default")
    replies = parser.add_mutually_exclusive_group()
    replies.add_argument("--speak", action="store_true", help="Play Cartesia status prompts (use headphones)")
    replies.add_argument("--reply-wav", action="store_true",
                         help="For Cartesia WAV replay, export the last spoken status under data/asr")
    parser.add_argument("--voice-log", action="store_true", help="Log redacted Cartesia events under data/asr")
    parser.add_argument("--asr-model-dir", type=Path, help="Local SenseVoice int8 directory")
    parser.add_argument("--partial", action="store_true", help="Unfinished ASR hypothesis")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--replay-clock", action="store_true", help="Use the simulated clock, never ADB")
    mode_group.add_argument("--live-a11y", action="store_true", help="Execute on live phone via a11y_bridge v0.2.x")
    mode_group.add_argument("--dry-run", action="store_true", help="Print plan without phone or server access")
    parser.add_argument("--verify-existing", action="store_true",
                        help="Social replay: read favorite state without toggling it")
    parser.add_argument("--social-llm", action="store_true", help="Local content relevance only, independent of C07")
    parser.add_argument("--width", type=int, default=1080, help="Screen width for --live-a11y")
    parser.add_argument("--height", type=int, default=2400, help="Screen height for --live-a11y")
    parser.add_argument("--use-llm", action="store_true", help="Enable C07-gated TextRouter check")
    parser.add_argument("--c07-report", type=Path, default=None, help="Directory with verified C07 run.json + summary.json")
    parser.add_argument("--model-tag", default="", help="Expected model_tag in --c07-report/run.json")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="Local llama-server URL when --c07-report passes")
    args = parser.parse_args()
    if args.asr_text is None and args.partial:
        parser.error("--partial requires --asr-text")
    if args.asr_provider == "cartesia":
        if not (args.mic or args.audio_file) or args.asr_model_dir or args.replay_clock or args.use_llm:
            parser.error("Cartesia requires --mic or --audio-file without local models or clock replay")
        if args.dry_run:
            parser.error("--dry-run is offline. Omit it for Cartesia API parsing without phone actions")
        if args.audio_file and args.live_a11y:
            parser.error("Cartesia WAV replay is parse-only")
        if args.mic and args.reply_wav:
            parser.error("--reply-wav requires --audio-file")
        from cartesia_voice import run_cartesia
        return run_cartesia(args)
    if args.speak or args.voice_log or args.reply_wav:
        parser.error("--speak, --reply-wav and --voice-log require --asr-provider cartesia")
    if args.mic:
        if not args.asr_model_dir or args.replay_clock or args.use_llm:
            parser.error("--mic requires --asr-model-dir and social-only mode")
        from voice_mic import microphone
        return microphone(args)
    if (args.audio_file is None) != (args.asr_model_dir is None):
        parser.error("--audio-file and --asr-model-dir must be used together")
    if args.instruction is not None:
        result = _dispatch(args, Utterance(args.instruction))
    else:
        event = (recognize_file(args.audio_file, args.asr_model_dir) if args.audio_file is not None
                 else Transcript(args.asr_text, not args.partial))
        session = ASRSession(lambda text: _dispatch(args, Utterance(text, "asr")))
        result = session.push(event) if event is not None else no_action("reject", "asr_unavailable")
    result.setdefault("mode", "parse_only")
    print(json.dumps(result, ensure_ascii=False))
    summary = result.get("summary")
    if args.live_a11y and isinstance(summary, dict):
        print(
            f"[Summary] {summary.get('app')} {summary.get('action')}「{summary.get('topic')}」"
            f" | 浏览 {summary.get('viewed')} 条 | 新收藏 {summary.get('saved')} 条"
            f" | 已收藏 {summary.get('already_saved')} 条 | 跳过 {summary.get('skipped')} 条"
            f" | 总耗时 {summary.get('total_ms')} ms",
            file=sys.stderr,
        )
        for it in summary.get("items", []):
            print(
                f"  #{it.get('index')} [{it.get('outcome')}] model={it.get('model')} kw={it.get('keyword')} "
                f"({it.get('ms')} ms) {it.get('caption') or '(无正文)'}",
                file=sys.stderr,
            )
    return 0 if result["status"] in ("ok", "ready") else 2


def _dispatch(args, utterance):
    router: Optional[TextRouter] = None
    if args.use_llm and args.c07_report is not None:
        try:
            router = make_c07_http_router(
                args.c07_report, base_url=args.base_url, expected_model_tag=args.model_tag,
            )
        except C07GateError as exc:
            out = dict(source=utterance.source, status="reject", goal=None,
                       reason="c07_gate_closed", gate_detail=str(exc), actions=0, verified=[],
                       mode="live_a11y" if args.live_a11y else ("offline_clock" if args.replay_clock else "parse_only"))
            return out

    if args.replay_clock:
        bridge = ClockReplay().bridge()
        poll_interval = 0.0
        mode_name = "offline_clock"
    elif args.live_a11y:
        bridge = live_a11y_bridge(args.width, args.height)
        poll_interval = 0.25
        mode_name = "live_a11y"
    else:
        bridge = None
        poll_interval = 0.0
        mode_name = "parse_only"

    executor = None
    if args.live_a11y:
        from functools import partial
        from social_agent import run_social
        executor = partial(run_social, width=args.width, height=args.height, verify_existing=args.verify_existing,
                           model_url=args.base_url if args.social_llm else None)
    elif args.dry_run:
        mode_name = "dry_run"
    result = run(utterance, bridge, use_llm=args.use_llm, poll_interval=poll_interval,
                 router=router, social_executor=executor)
    result["mode"] = mode_name
    return result


if __name__ == "__main__":
    raise SystemExit(main())
