#!/usr/bin/env python3
"""Client for the PocketGUI accessibility bridge (android/a11y_bridge): UI tree without `uiautomator dump`.

The phone AccessibilityService serialises the live tree in uiautomator's XML dialect and can run
identity-checked ACTION_CLICK, scroll and BACK. It is reached through `adb forward`, so it needs
the same USB debugging link as before.

Why a second backend: `uiautomator dump` waits for the UI to go idle and gives up on screens with
continuous animation, and it starts a fresh process on the phone for every dump.

The two backends cannot be mixed within a session: `uiautomator dump` disconnects every running
accessibility service, this one included, until it exits. `ui_tree.dump_xml` therefore never falls
back from one to the other.

    python a11y_bridge.py install android/a11y_bridge/build/pocketgui-bridge.apk
    python a11y_bridge.py enable
    python a11y_bridge.py status
    python a11y_bridge.py selfcheck -n 20
    python a11y_bridge.py disable
"""

import argparse
import json
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import ui_tree

PACKAGE = "dev.pocketgui.bridge"
SERVICE = PACKAGE + "/.TreeService"
SOCKET_NAME = "pocketgui_a11y"
PROTOCOL = 1

_ADB_ERRORS = (subprocess.SubprocessError, OSError)
_port: Optional[int] = None
last_meta: Dict = {}
"""Header of the most recent reply, or {"ok": False, "error": ...} when there was none. For diagnostics."""

# HyperOS Greeze re-freezes the bridge ~3 s after a thaw. In-process timers stop once frozen;
# only an external `am start` from adb keeps ping reachable while a third-party app is foreground.
_KEEP_INTERVAL_S = 1.0
_keep_stop = threading.Event()
_keep_lock = threading.Lock()
_keep_thread: Optional[threading.Thread] = None


class BridgeError(Exception):
    """The service could not be reached or broke the protocol."""


# --------------------------------------------------------------------------- transport

def _adb_text(*args: str, timeout: int = 10) -> str:
    return ui_tree.adb(*args, timeout=timeout).decode("utf-8", "replace")


def _forward_port() -> int:
    """Host TCP port forwarded to the service socket, creating the forward on first use."""
    global _port
    if _port is None:
        # Reuse an existing forward so repeated runs do not leak one port each.
        for line in _adb_text("forward", "--list").splitlines():
            m = re.search(r"tcp:(\d+)\s+localabstract:" + re.escape(SOCKET_NAME) + r"\s*$", line)
            if m:
                _port = int(m.group(1))
                break
        else:
            reply = _adb_text("forward", "tcp:0", "localabstract:" + SOCKET_NAME).strip()
            if not reply.isdigit():
                raise BridgeError("forward_failed")
            _port = int(reply)
    return _port


def _roundtrip(port: int, line: str, timeout: float) -> Tuple[Dict, bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(line.encode("utf-8") + b"\n")
        with sock.makefile("rb") as f:
            head = f.readline(1 << 16)
            if not head.endswith(b"\n"):
                # adb accepts the TCP connection even when nothing listens on the phone, then drops it.
                raise BridgeError("not_listening")
            try:
                meta = json.loads(head)
                size = int(meta["len"])
            except (ValueError, KeyError, TypeError) as e:
                raise BridgeError("bad_header") from e
            body = f.read(size)
            if len(body) != size:
                raise BridgeError("short_body")
            return meta, body


def thaw() -> None:
    """Ask HyperOS to unfreeze the bridge. A started service is the documented thaw path."""
    try:
        ui_tree.adb("shell", "am", "start-foreground-service", "-n", PACKAGE + "/.KeepAliveService")
    except _ADB_ERRORS:
        try:
            ui_tree.adb("shell", "am", "startservice", "-n", PACKAGE + "/.KeepAliveService")
        except _ADB_ERRORS:
            pass


def start_keep_loop() -> None:
    """Keep issuing the adb thaw while this process is talking to the bridge."""
    global _keep_thread
    with _keep_lock:
        if _keep_thread is not None and _keep_thread.is_alive():
            return
        _keep_stop.clear()

        def _run() -> None:
            thaw()
            while not _keep_stop.wait(_KEEP_INTERVAL_S):
                thaw()

        _keep_thread = threading.Thread(target=_run, name="pocketgui-keepalive", daemon=True)
        _keep_thread.start()


def stop_keep_loop() -> None:
    _keep_stop.set()


def request(command: str, timeout: float = 5.0, retries: int = 2, **args) -> Tuple[Dict, bytes]:
    """Send one command. Raises BridgeError if the service is unreachable."""
    global _port, last_meta
    start_keep_loop()
    line = " ".join([command] + [f"{k}={quote(str(v), safe='')}" for k, v in args.items()])
    error = "unreachable"
    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            meta, body = _roundtrip(_forward_port(), line, timeout)
            last_meta = meta
            return meta, body
        except (OSError, BridgeError, *_ADB_ERRORS) as e:
            error = str(e) or type(e).__name__
            # The forward disappears when adb restarts or the cable is replugged; rebuild it once.
            _port = None
            if attempt + 1 < attempts:
                thaw()
    last_meta = {"ok": False, "error": error}
    raise BridgeError(error)


# --------------------------------------------------------------------------- queries

def ping(timeout: float = 2.0) -> Optional[Dict]:
    """Service header if it is connected and speaks our protocol, else None."""
    try:
        meta, _ = request("ping", timeout=timeout)
    except BridgeError:
        return None
    return meta if meta.get("ok") and meta.get("v") == PROTOCOL else None


def timed_call(command: str, timeout: float = 2.0, retries: int = 1, **args) -> Dict:
    """One command with wall time. Failures stay in the dict so a probe can keep going."""
    t0 = time.perf_counter()
    try:
        meta, body = request(command, timeout=timeout, retries=retries, **args)
        wall_ms = round((time.perf_counter() - t0) * 1000, 1)
        ok = bool(meta.get("ok")) and (command != "ping" or meta.get("v") == PROTOCOL)
        if command == "dump":
            ok = ok and not meta.get("truncated") and b"<hierarchy" in body
        return {
            "ok": ok,
            "wall_ms": wall_ms,
            "handle_ms": meta.get("handle_ms"),
            "queue_ms": meta.get("queue_ms"),
            "lane": meta.get("lane"),
            "error": None if ok else meta.get("error") or "not_ok",
            "pid": meta.get("pid"),
            "seq": meta.get("seq"),
            "last_event_age_ms": meta.get("last_event_age_ms"),
            "nodes": meta.get("nodes"),
            "walk_ms": meta.get("ms"),
            "pkg": meta.get("pkg"),
            "bytes": len(body),
        }
    except BridgeError as e:
        return {
            "ok": False,
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "handle_ms": None,
            "queue_ms": None,
            "lane": None,
            "error": str(e) or last_meta.get("error") or "unreachable",
            "pid": None,
            "seq": None,
            "last_event_age_ms": None,
            "nodes": None,
            "walk_ms": None,
            "pkg": None,
            "bytes": 0,
        }


def _skipped_dump(reason: str) -> Dict:
    return {
        "ok": False,
        "wall_ms": 0.0,
        "handle_ms": None,
        "queue_ms": None,
        "lane": None,
        "error": reason,
        "pid": None,
        "seq": None,
        "last_event_age_ms": None,
        "nodes": None,
        "walk_ms": None,
        "pkg": None,
        "bytes": 0,
    }


def probe_once(ping_timeout: float = 2.0, dump_timeout: float = 6.0) -> Dict:
    """Ping then dump on the current screen, keeping the two timings apart.

    A failed ping skips dump: repeating a 6 s dump timeout only hides the ping failure.
    """
    thaw()
    ping_row = timed_call("ping", timeout=ping_timeout, retries=2)
    if not ping_row["ok"]:
        return {"ping": ping_row, "dump": _skipped_dump("skipped_after_ping_failure")}
    dump_row = timed_call("dump", timeout=dump_timeout, retries=1, windows="active", fresh=1)
    return {"ping": ping_row, "dump": dump_row}


def new_action_id() -> str:
    return uuid.uuid4().hex


def _bounds_text(bounds: Union[str, Sequence[int]]) -> str:
    if isinstance(bounds, str):
        return bounds
    left, top, right, bottom = (int(v) for v in bounds)
    return f"[{left},{top}][{right},{bottom}]"


def _action(command: str, timeout: float, retries: int, **args) -> Dict:
    """Run one native action. Never falls back to `adb shell input`."""
    try:
        meta, body = request(command, timeout=timeout, retries=retries, **args)
    except BridgeError as e:
        return {
            "ok": False,
            "performed": False,
            "duplicate": False,
            "changed": False,
            "error": str(e) or last_meta.get("error") or "unreachable",
            "action_id": args.get("action_id"),
            "xml": None,
        }
    xml = None
    if body and b"<hierarchy" in body and not meta.get("truncated"):
        xml = body.decode("utf-8", "replace")
    return {
        "ok": bool(meta.get("ok")),
        "performed": bool(meta.get("performed")),
        "duplicate": bool(meta.get("duplicate")),
        "changed": bool(meta.get("changed")),
        "status": meta.get("status"),
        "error": None if meta.get("ok") else meta.get("error") or "not_ok",
        "action_id": meta.get("action_id") or args.get("action_id"),
        "pkg": meta.get("pkg") or meta.get("readback_pkg"),
        "seq": meta.get("seq"),
        "xml": xml,
        "readback_ok": meta.get("readback_ok"),
    }


def click(package: str, label: str, bounds: Union[str, Sequence[int]], *,
          non_editable: bool = False, action_id: Optional[str] = None, timeout: float = 2.0, readback: bool = True,
          retries: int = 2) -> Dict:
    """ACTION_CLICK on the unique active-window node matching package, label and bounds.

    The same ``action_id`` is reused across transport retries so a lost reply cannot click twice.
    A timeout or unconfirmed receipt must be judged by a fresh dump, never by issuing a new click.

    ``non_editable`` leaves text fields out of the uniqueness check, for a target that is not one
    itself. A service without support ignores it and may answer ``ambiguous_target``.
    """
    return _action(
        "click", timeout=timeout + (4.0 if readback else 1.0), retries=retries,
        pkg=package, label=label, bounds=_bounds_text(bounds),
        **({"non_editable": 1} if non_editable else {}),
        action_id=action_id or new_action_id(), timeout_ms=int(timeout * 1000),
        readback=int(readback),
    )


def scroll(package: str, direction: str = "forward", *, label: str = "",
           bounds: Optional[Union[str, Sequence[int]]] = None, innermost: bool = False,
           outward: bool = False, action_id: Optional[str] = None, timeout: float = 2.0, readback: bool = True,
           retries: int = 2) -> Dict:
    """Scroll the unique scrollable node. ``direction`` is ``forward`` or ``backward``.

    ``innermost`` picks the deepest of several nested scrollables that share ``bounds``, such as
    the list inside a ViewPager. A service without support ignores it and answers
    ``ambiguous_target``, so nothing is scrolled by mistake.

    ``outward`` picks the container directly around the innermost one, such as the feed around the
    photos of a post. It needs bridge v0.3.4 and is sent alone, so an older service refuses it too.
    """
    args = dict(
        pkg=package, dir=direction, label=label,
        action_id=action_id or new_action_id(), timeout_ms=int(timeout * 1000),
        readback=int(readback),
    )
    if bounds is not None:
        args["bounds"] = _bounds_text(bounds)
    if outward:
        args["outward"] = 1
    elif innermost:
        args["innermost"] = 1
    return _action("scroll", timeout=timeout + (4.0 if readback else 1.0), retries=retries, **args)


def back(*, package: str = "", action_id: Optional[str] = None, timeout: float = 2.0,
         readback: bool = True, retries: int = 2) -> Dict:
    """GLOBAL_ACTION_BACK. Optional package must match the active window."""
    return _action(
        "back", timeout=timeout + (4.0 if readback else 1.0), retries=retries,
        pkg=package, action_id=action_id or new_action_id(),
        timeout_ms=int(timeout * 1000), readback=int(readback),
    )


def _rid_args(label: str, rid: str) -> Dict[str, str]:
    """`rid` identifies a blank field only; it is never sent next to a usable label."""
    return {"rid": rid} if rid and not label else {}


def focus(package: str, label: str, bounds: Union[str, Sequence[int]], *,
          rid: str = "", action_id: Optional[str] = None, timeout: float = 2.0, readback: bool = True,
          retries: int = 2) -> Dict:
    """Focus the unique editable/focusable node. Does not submit or send Enter.

    Requires bridge v0.3.0. A v0.2.1 service returns ``unknown_command``; callers must
    not fall back to coordinate taps or ``adb shell input``.

    ``rid`` is the full resource-id of a field that has no label at all. A service without
    ``rid`` support answers ``missing_identity``.
    """
    return _action(
        "focus", timeout=timeout + (4.0 if readback else 1.0), retries=retries,
        pkg=package, label=label, bounds=_bounds_text(bounds), **_rid_args(label, rid),
        action_id=action_id or new_action_id(), timeout_ms=int(timeout * 1000),
        readback=int(readback),
    )


def set_text(package: str, label: str, bounds: Union[str, Sequence[int]], text: str, *,
             rid: str = "", action_id: Optional[str] = None, timeout: float = 2.0, readback: bool = True,
             retries: int = 2) -> Dict:
    """ACTION_SET_TEXT on the unique editable node. Never appends Enter or clicks submit.

    ``rid`` works as in :func:`focus`.
    """
    return _action(
        "set_text", timeout=timeout + (4.0 if readback else 1.0), retries=retries,
        pkg=package, label=label, bounds=_bounds_text(bounds), text=text, **_rid_args(label, rid),
        action_id=action_id or new_action_id(), timeout_ms=int(timeout * 1000),
        readback=int(readback),
    )


def ime_enter(package: str, label: str, bounds: Union[str, Sequence[int]], *,
              rid: str = "", action_id: Optional[str] = None, timeout: float = 2.0, readback: bool = True,
              retries: int = 2) -> Dict:
    """Explicit native ACTION_IME_ENTER on the unique editable node.

    Requires bridge v0.3.1 (API 30+). Never implied by :func:`set_text` and never falls back to
    ``adb shell input``. ``rid`` works as in :func:`focus`.
    """
    return _action(
        "ime_enter", timeout=timeout + (4.0 if readback else 1.0), retries=retries,
        pkg=package, label=label, bounds=_bounds_text(bounds), **_rid_args(label, rid),
        action_id=action_id or new_action_id(), timeout_ms=int(timeout * 1000),
        readback=int(readback),
    )


def dump_xml(retries: int = 3, windows: str = "active", fresh: bool = True, timeout: float = 6.0) -> Optional[str]:
    """Current UI tree as uiautomator-compatible XML, or None.

    None covers every case where the tree cannot be trusted as a complete picture of the screen:
    service unreachable, no window root yet, or a walk cut short by the node or time limit.
    """
    for attempt in range(max(1, retries)):
        if attempt:
            time.sleep(0.15)
        try:
            meta, body = request("dump", timeout=timeout, windows=windows, fresh=int(fresh))
        except BridgeError:
            continue
        if meta.get("ok") and not meta.get("truncated"):
            xml = body.decode("utf-8", "replace")
            if "<hierarchy" in xml:
                return xml
    return None


def wait_idle(quiet_ms: int = 300, timeout_ms: int = 3000) -> Optional[bool]:
    """Block until the UI has produced no events for quiet_ms. False on timeout, None if unreachable.

    Screens that animate continuously never go quiet, so callers must treat False as normal.
    """
    try:
        meta, _ = request("wait_idle", timeout=timeout_ms / 1000 + 3, quiet_ms=quiet_ms, timeout_ms=timeout_ms)
    except BridgeError:
        return None
    return bool(meta.get("idle")) if meta.get("ok") else None


# --------------------------------------------------------------------------- lifecycle

def _component_matches(entry: str) -> bool:
    pkg, _, cls = entry.strip().partition("/")
    return pkg == PACKAGE and cls in (".TreeService", PACKAGE + ".TreeService")


def _enabled_services() -> List[str]:
    raw = _adb_text("shell", "settings", "get", "secure", "enabled_accessibility_services").strip()
    return [] if raw in ("", "null") else [s for s in raw.split(":") if s.strip()]


def _write_enabled_services(services: List[str]) -> None:
    if services:
        ui_tree.adb("shell", "settings", "put", "secure", "enabled_accessibility_services", ":".join(services))
        ui_tree.adb("shell", "settings", "put", "secure", "accessibility_enabled", "1")
    else:
        ui_tree.adb("shell", "settings", "delete", "secure", "enabled_accessibility_services")
        ui_tree.adb("shell", "settings", "put", "secure", "accessibility_enabled", "0")


def installed() -> bool:
    try:
        return _adb_text("shell", "pm", "path", PACKAGE).startswith("package:")
    except _ADB_ERRORS:
        return False


def install(apk: str) -> None:
    ui_tree.adb("install", "-r", apk, timeout=120)


def enable(wait_s: float = 10.0) -> bool:
    """Turn the service on, keeping any other accessibility services. True once it answers."""
    try:
        # Android 13+ blocks accessibility for sideloaded apps until this is lifted. adb installs are
        # usually exempt, in which case this is a no-op.
        ui_tree.adb("shell", "appops", "set", PACKAGE, "ACCESS_RESTRICTED_SETTINGS", "allow")
    except _ADB_ERRORS:
        pass
    try:
        ui_tree.adb("shell", "pm", "grant", PACKAGE, "android.permission.POST_NOTIFICATIONS")
    except _ADB_ERRORS:
        pass
    try:
        ui_tree.adb("shell", "cmd", "appops", "set", PACKAGE, "RUN_ANY_IN_BACKGROUND", "allow")
    except _ADB_ERRORS:
        pass
    try:
        ui_tree.adb("shell", "cmd", "appops", "set", PACKAGE, "SCHEDULE_EXACT_ALARM", "allow")
    except _ADB_ERRORS:
        pass
    thaw()
    start_keep_loop()
    services = _enabled_services()
    if not any(_component_matches(s) for s in services):
        _write_enabled_services(services + [SERVICE])
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if ping():
            return True
        time.sleep(0.4)
    return False


def disable() -> None:
    """Turn the service off, leaving other accessibility services as they were."""
    stop_keep_loop()
    services = _enabled_services()
    kept = [s for s in services if not _component_matches(s)]
    if kept != services:
        _write_enabled_services(kept)


def status() -> Dict:
    out = {"installed": installed(), "enabled": False, "connected": False}
    try:
        out["enabled"] = any(_component_matches(s) for s in _enabled_services())
    except _ADB_ERRORS:
        pass
    meta = ping()
    if meta:
        out.update(connected=True, api=meta.get("api"), uptime_ms=meta.get("uptime_ms"))
    return out


# --------------------------------------------------------------------------- comparison

_IDENTITY = ("package", "class", "resource-id", "text", "content-desc", "bounds", "clickable", "checkable", "enabled")


def compare_trees(reference_xml: str, candidate_xml: str, sample: int = 8) -> Dict:
    """How much of `reference_xml` is present in `candidate_xml`, as multisets of node identities.

    Recall is reported for all nodes and separately for actionable ones, since a missing button matters
    more than a missing layout container. On a screen that is changing, two dumps taken at different
    moments differ for that reason alone; compare same-backend pairs to measure that baseline.
    """
    def identities(xml: str, actionable_only: bool) -> Counter:
        return Counter(
            tuple(n.attr.get(k, "") for k in _IDENTITY)
            for n in ui_tree.parse(xml)
            if n.actionable or not actionable_only
        )

    out: Dict = {}
    for name, actionable_only in (("all", False), ("actionable", True)):
        ref, cand = identities(reference_xml, actionable_only), identities(candidate_xml, actionable_only)
        matched = sum((ref & cand).values())
        total = sum(ref.values())
        out[name] = {
            "reference": total,
            "candidate": sum(cand.values()),
            "matched": matched,
            "recall": round(matched / total, 4) if total else None,
            "missing": [dict(zip(_IDENTITY, k)) for k in list((ref - cand).elements())[:sample]],
            "extra": [dict(zip(_IDENTITY, k)) for k in list((cand - ref).elements())[:sample]],
        }
    return out


# --------------------------------------------------------------------------- device self-check

def _percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def selfcheck(n: int = 20, compare: bool = True) -> Dict:
    """Go/no-go numbers for the current screen. Leave the phone on the screen you want measured.

    With compare=True this also runs `uiautomator dump` once, which knocks the service offline while
    it runs. rebind_ms is how long after that command returns the service answers again (None if it
    does not come back within 15 s).
    """
    report: Dict = {"status": status()}
    if not report["status"]["connected"]:
        return report

    wall, walk, nodes, failures = [], [], [], 0
    first_xml = None
    for _ in range(n):
        t0 = time.perf_counter()
        xml = dump_xml(retries=1)
        wall.append((time.perf_counter() - t0) * 1000)
        if xml is None:
            failures += 1
            continue
        first_xml = first_xml or xml
        walk.append(float(last_meta.get("ms", 0)))
        nodes.append(int(last_meta.get("nodes", 0)))
    report["a11y"] = {
        "attempts": n,
        "failures": failures,
        "package": last_meta.get("pkg"),
        "nodes_median": statistics.median(nodes) if nodes else None,
        "wall_ms_p50": round(_percentile(wall, 0.5), 1),
        "wall_ms_p90": round(_percentile(wall, 0.9), 1),
        "walk_ms_p50": round(_percentile(walk, 0.5), 1) if walk else None,
        "last_error": None if not failures else last_meta.get("error"),
    }
    if not compare or first_xml is None:
        return report

    # Baseline for a moving screen: how different are two bridge dumps taken back to back?
    again = dump_xml(retries=1)
    if again:
        report["self_recall"] = compare_trees(first_xml, again, sample=0)["all"]["recall"]

    t0 = time.perf_counter()
    reference = ui_tree.dump_uiautomator(retries=1)
    report["uiautomator"] = {"ok": reference is not None, "wall_ms": round((time.perf_counter() - t0) * 1000, 1)}
    t1 = time.perf_counter()
    while ping() is None and time.perf_counter() - t1 < 15:
        time.sleep(0.2)
    report["rebind_ms"] = round((time.perf_counter() - t1) * 1000, 1) if ping() else None
    if reference:
        candidate = dump_xml(retries=3)
        if candidate:
            report["vs_uiautomator"] = compare_trees(reference, candidate)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="PocketGUI accessibility bridge control")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="installed / enabled / connected")
    sub.add_parser("enable", help="turn the service on (keeps other accessibility services)")
    sub.add_parser("disable", help="turn the service off")
    p_install = sub.add_parser("install", help="adb install -r an APK built by android/a11y_bridge/build_apk.py")
    p_install.add_argument("apk")
    p_dump = sub.add_parser("dump", help="print the current UI tree as XML")
    p_dump.add_argument("--windows", choices=("active", "all"), default="active")
    p_check = sub.add_parser("selfcheck", help="latency, failure rate and agreement with uiautomator on this screen")
    p_check.add_argument("-n", type=int, default=20)
    p_check.add_argument("--no-compare", action="store_true", help="skip the uiautomator comparison")
    sub.add_parser("probe", help="one ping then one dump, with wall / queue / handle times")
    args = ap.parse_args()

    if args.command == "status":
        print(json.dumps(status(), ensure_ascii=False, indent=2))
    elif args.command == "enable":
        ok = enable()
        print("connected" if ok else "enabled in settings, but the service did not answer")
        return 0 if ok else 1
    elif args.command == "disable":
        disable()
    elif args.command == "install":
        install(args.apk)
    elif args.command == "dump":
        xml = dump_xml(windows=args.windows)
        if xml is None:
            print(json.dumps(last_meta, ensure_ascii=False), file=sys.stderr)
            return 1
        sys.stdout.buffer.write(xml.encode("utf-8"))
    elif args.command == "selfcheck":
        print(json.dumps(selfcheck(args.n, compare=not args.no_compare), ensure_ascii=False, indent=2))
    elif args.command == "probe":
        row = probe_once()
        print(json.dumps(row, ensure_ascii=False, indent=2))
        return 0 if row["ping"]["ok"] and row["dump"]["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
