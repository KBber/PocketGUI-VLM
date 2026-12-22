"""Goal-directed navigation over trusted UI transitions, with independent verification."""

import re
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

from agent_step import guard
from router import decide
from ui_model import interactive_fingerprint, static_texts
from ui_tree import Node, candidates, foreground_package, norm


@dataclass(frozen=True)
class Route:
    source: str
    destination: str
    label: str
    launch_package: str = ""


@dataclass(frozen=True)
class Observation:
    page: str
    # Facts can overlap, e.g. the About page can already show the requested version.
    facts: frozenset[str]
    value: str = ""


@dataclass(frozen=True)
class Task:
    goal: str
    packages: frozenset[str]
    routes: tuple[Route, ...]
    observe: Callable[[Sequence[Node]], Observation]


@dataclass
class Progress:
    goal: str
    status: str = "need_human"
    reason: str = ""
    value: str = ""
    actions: int = 0
    verified: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


def plan(task: Task, page: str, visible: set[str], tried: set[Route]) -> list[Route]:
    """Shortest path whose first action is available and has not already been tried."""
    queue = deque([(page, [])])
    seen = {page}
    while queue:
        current, path = queue.popleft()
        for route in task.routes:
            if route.source != current or route.destination in seen or route in tried:
                continue
            if not path and not route.launch_package and norm(route.label) not in visible:
                continue
            if route.destination == task.goal:
                return path + [route]
            seen.add(route.destination)
            queue.append((route.destination, path + [route]))
    return []


def run_task(
    task: Task,
    read: Callable[[], Sequence[Node]],
    tap: Callable[[int, int], None],
    width: int,
    height: int,
    *,
    llm_select=None,
    launch: Optional[Callable[[str], None]] = None,
    scroll: Optional[Callable[[Tuple[int, int, int, int]], None]] = None,
    back: Optional[Callable[[], None]] = None,
    dry_run: bool = True,
    max_actions: int = 6,
    max_scrolls: int = 2,
    max_nav_retries: int = 1,
    timeout: float = 90,
    poll_interval: float = 0.5,
) -> Progress:
    """Replan from observed facts. Only declared navigation actions (plus bounded scroll/back) may be dispatched."""
    result = Progress(task.goal)
    subgoals = {task.goal, *(r.destination for r in task.routes)}
    deadline = time.monotonic() + timeout
    route_attempts: Dict[Route, int] = {}
    tried = {r for r in task.routes if r.launch_package and launch is None}
    scroll_counts: Dict[str, int] = {}
    back_counts: Dict[str, int] = {}
    pending = None
    unchanged = 0
    transient_errors = 0
    dispatch_uncertain = False

    def finish(reason: str, status: str = "need_human") -> Progress:
        result.status = status
        result.reason = reason
        return result

    def observe():
        try:
            return read()
        except (OSError, subprocess.SubprocessError, ET.ParseError, ValueError):
            return []

    # Bound even a constantly changing screen that invalidates every proposal.
    for _ in range(4 * max_actions + 4):
        if time.monotonic() >= deadline:
            return finish("timeout")
        nodes = observe()
        if not nodes:
            transient_errors += 1
            result.trace.append({"event": "observation_failed"})
            if transient_errors >= 2:
                return finish("observation_failed")
            time.sleep(poll_interval)
            continue
        transient_errors = 0
        pkg = foreground_package(nodes)
        if pkg not in task.packages or _has_foreign_overlay(nodes, task.packages):
            return finish("unexpected_package")
        local = [n for n in nodes if n.attr.get("package") == pkg]
        state = task.observe(local)
        if time.monotonic() >= deadline:
            return finish("timeout")
        for fact in sorted(state.facts & subgoals):
            if fact not in result.verified:
                result.verified.append(fact)
        if task.goal in state.facts:
            result.value = state.value
            return finish("goal_verified", "ok")

        if pending:
            if pending.destination in state.facts:
                event = "verified"
            elif state.page != pending.source and state.page != "unknown":
                event = "replan"
            else:
                unchanged += 1
                if unchanged < 2:
                    result.trace.append({"event": "wait", "page": state.page})
                    time.sleep(poll_interval)
                    continue
                if dispatch_uncertain:
                    return finish("dispatch_unknown")
                event = "no_progress"
            result.trace.append({"event": event, "page": state.page})
            pending = None
            dispatch_uncertain = False
        if result.actions >= max_actions:
            return finish("action_budget")

        controls = candidates(local, width, height)
        labels = {norm(label) for node in controls for label in node.labels()}
        path = plan(task, state.page, labels, tried)
        # Optional idempotent navigation retry (R05): only when no untried path exists,
        # never retries launch_package or uncertain dispatches, bounded by max_nav_retries.
        if not path and max_nav_retries > 1:
            retry_blocked = {
                r for r in tried
                if r.launch_package or route_attempts.get(r, 0) >= max_nav_retries
            }
            path = plan(task, state.page, labels, retry_blocked)
        if not path:
            # R04: Bounded scroll exploration when a scrollable container is visible
            scrollables = [n for n in local if n.flag("scrollable") and n.area > 0]
            if scrollables and scroll_counts.get(state.page, 0) < max_scrolls:
                sc = max(scrollables, key=lambda n: n.area)
                if scroll is not None and not dry_run:
                    if result.actions >= max_actions:
                        return finish("action_budget")
                    result.trace.append({"event": "scroll", "page": state.page, "bounds": list(sc.bounds), "dispatched": True})
                    scroll_counts[state.page] = scroll_counts.get(state.page, 0) + 1
                    result.actions += 1
                    try:
                        scroll(sc.bounds)
                    except (OSError, subprocess.SubprocessError):
                        return finish("dispatch_unknown")
                    time.sleep(poll_interval)
                    continue
                result.trace.append({"event": "scroll", "page": state.page, "bounds": list(sc.bounds), "dispatched": False})
                scroll_counts[state.page] = max_scrolls

            # Bounded back recovery when stranded on an unknown subpage
            if state.page == "unknown" and back is not None and not dry_run and back_counts.get(state.page, 0) < 1:
                if result.actions >= max_actions:
                    return finish("action_budget")
                result.trace.append({"event": "back", "page": state.page, "dispatched": True})
                back_counts[state.page] = back_counts.get(state.page, 0) + 1
                result.actions += 1
                try:
                    back()
                except (OSError, subprocess.SubprocessError):
                    return finish("dispatch_unknown")
                time.sleep(poll_interval)
                continue

            if not result.trace or result.trace[-1]["event"] != "no_route":
                result.trace.append({"event": "no_route", "page": state.page})
                time.sleep(poll_interval)
                continue
            return finish("no_safe_route")
        route = path[0]
        proposal = {"event": "plan", "page": state.page, "path": [step.label for step in path]}
        result.trace.append(proposal)
        if route.launch_package:
            # Only trusted task definitions can supply a package. Never use a screen label.
            if route.launch_package not in task.packages or launch is None:
                return finish("guard_block")
            proposal["layer"] = "package_launch"
        else:
            pool = [n for n in controls if any(norm(s) == norm(route.label) for s in n.labels())]
            decision = decide(
                f"为完成{task.goal}，打开{route.label}", route.label, pool, width, height,
                llm_select=llm_select,
            )
            proposal.update(layer=decision.layer, candidates=len(pool), latency_ms=decision.latency_ms)
            if decision.node is None or decision.point is None:
                tried.add(route)
                continue
            verdict = guard({"action": "click"}, decision.node, pkg, task.packages)
            if verdict != "allow":
                return finish("guard_" + verdict)
        if time.monotonic() >= deadline:
            return finish("timeout")
        if dry_run:
            return finish("proposed", "dry_run")

        # A model call or animation can invalidate the selection before dispatch.
        # Compare interactive elements (ignoring ticking static text like download %), plus target stability.
        fresh = observe()
        if fresh and (foreground_package(fresh) != pkg or _has_foreign_overlay(fresh, task.packages)):
            return finish("unexpected_package")
        if not fresh or interactive_fingerprint(fresh, width, height) != interactive_fingerprint(nodes, width, height):
            result.trace.append({"event": "stale_target"})
            continue
        if not route.launch_package:
            fresh_local = [n for n in fresh if n.attr.get("package") == pkg]
            fresh_controls = candidates(fresh_local, width, height)
            target_still_valid = any(
                n.bounds == decision.node.bounds and any(norm(s) == norm(route.label) for s in n.labels())
                for n in fresh_controls
            )
            if not target_still_valid:
                result.trace.append({"event": "stale_target"})
                continue
        if time.monotonic() >= deadline:
            return finish("timeout")
        tried.add(route)
        route_attempts[route] = route_attempts.get(route, 0) + 1
        pending = route
        unchanged = 0
        result.actions += 1
        try:
            if route.launch_package:
                launch(route.launch_package)
            else:
                tap(*decision.point)
        except (OSError, subprocess.SubprocessError):
            # A lost ADB response does not establish whether the phone received the tap.
            dispatch_uncertain = True
            result.trace.append({"event": "dispatch_unknown"})
        time.sleep(poll_interval)
    return finish("observation_budget")


def _has_foreign_overlay(nodes: Sequence[Node], allowed: frozenset[str]) -> bool:
    ignore = allowed | {"", "com.android.systemui"}
    return any(n.attr.get("package", "") not in ignore for n in nodes)


def _has_actionable_ancestor(node: Node) -> bool:
    cur = node.parent
    while cur is not None:
        if cur.actionable:
            return True
        cur = cur.parent
    return False


HOME = "com.miui.home"
SETTINGS = "com.android.settings"
ABOUT = ("我的设备", "关于手机", "About phone", "My device")
DETAILS = ("详细信息与规格", "全部参数与信息", "全部参数", "Detailed info and specs", "All specs")
GOALS = {"打开设置": "settings", "查看手机信息": "about", "查看系统版本": "version"}


SETTINGS_ROOT_TITLES = ("设置", "Settings")


def _settings_state(nodes: Sequence[Node]) -> Observation:
    if foreground_package(nodes) == HOME:
        return Observation("home", frozenset({"home"}))
    titles = {norm(text) for _, text in static_texts(nodes)}
    if any(norm(label) in titles for label in ABOUT + DETAILS):
        facts = {"settings", "about"}
        # Require a version value in the named field or its own row. A menu title
        # or an unrelated number (storage, battery, device model) is not evidence.
        for node in nodes:
            for key in ("text", "content-desc"):
                text = node.attr.get(key, "").strip()
                m = re.fullmatch(
                    r"(Android\s*版本|Android version|系统版本|MIUI\s*版本|OS\s*版本|OS version)[：:,，\s]*(.*)",
                    text, re.IGNORECASE,
                )
                if not m:
                    continue
                values = [m[2]]
                if not m[2] and node.parent and len(node.parent.children) == 2:
                    values = [
                        lbl
                        for s in node.parent.children if s is not node
                        for lbl in (s.labels() or [s.attr.get("text", "")])
                    ]
                for value in values:
                    head = value.split("|", 1)[0].strip()
                    if re.fullmatch(r"(?:Android\s+)?\d{1,2}(?:\.\d+)*(?:[. -][A-Za-z0-9._-]+)?", head):
                        facts.add("version")
                        return Observation("about", frozenset(facts), f"{m[1]} {head}")
        return Observation("about", frozenset(facts))

    actionable_labels = {
        norm(lbl) for n in nodes if n.actionable for lbl in n.labels()
    }
    is_settings_root = (
        any(norm(t) in titles for t in SETTINGS_ROOT_TITLES)
        or any(norm(lbl) in actionable_labels for lbl in ABOUT + DETAILS)
    )
    if is_settings_root:
        return Observation("settings", frozenset({"settings"}))
    return Observation("unknown", frozenset())


def settings_task(instruction: str) -> Task:
    routes = (
        *(Route("home", "settings", label) for label in ("设置", "Settings")),
        Route("home", "settings", "启动系统设置", launch_package=SETTINGS),
        *(Route("settings", "about", label) for label in ABOUT),
        *(Route(source, "version", label) for source in ("settings", "about") for label in DETAILS),
    )
    return Task(GOALS[instruction], frozenset({HOME, SETTINGS}), routes, _settings_state)
