"""Android UI accessibility tree (uiautomator) parser, matcher, snapper, and page summary extractor."""

import hashlib
import os
import re
import shutil
import subprocess
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from xml.sax.saxutils import quoteattr

BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
ROOT_DIR = Path(__file__).resolve().parent


def find_adb() -> str:
    local = ROOT_DIR / "adb.exe"
    if local.exists():
        return str(local)
    found = shutil.which("adb") or shutil.which("adb.exe")
    if found:
        return found
    raise FileNotFoundError("adb.exe not found in repo root or PATH.")


def adb(*args: str, timeout: int = 30) -> bytes:
    exe = find_adb()
    return subprocess.run(
        [exe, *args],
        check=True,
        capture_output=True,
        timeout=timeout,
    ).stdout


def ui_backend() -> str:
    """Which source `dump_xml` reads from: POCKETGUI_UI_BACKEND = "uiautomator" (default) or "a11y"."""
    choice = os.environ.get("POCKETGUI_UI_BACKEND", "uiautomator").strip().lower()
    if choice not in ("uiautomator", "a11y"):
        raise RuntimeError(f"POCKETGUI_UI_BACKEND must be 'uiautomator' or 'a11y', got {choice!r}")
    return choice


def dump_xml(retries: int = 3, remote: str = "/sdcard/pocketgui_ui.xml") -> Optional[str]:
    """Live UI tree as uiautomator-format XML from the configured backend; None on failure.

    There is deliberately no fallback between backends: `uiautomator dump` disconnects every running
    accessibility service while it runs, so falling back to it would take the a11y bridge offline.
    """
    if ui_backend() == "a11y":
        import a11y_bridge  # imported here because a11y_bridge imports this module
        return a11y_bridge.dump_xml(retries=retries)
    return dump_uiautomator(retries, remote)


def dump_uiautomator(retries: int = 3, remote: str = "/sdcard/pocketgui_ui.xml") -> Optional[str]:
    """Dump live uiautomator XML cleanly (removes stale remote file first; returns None on failure)."""
    for _ in range(retries):
        try:
            adb("shell", "rm", "-f", remote, timeout=10)
            adb("shell", "uiautomator", "dump", remote, timeout=20)
            xml = adb("exec-out", "cat", remote, timeout=15).decode("utf-8", "replace")
            if "<hierarchy" in xml:
                return xml
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
        time.sleep(0.4)
    return None


@dataclass(eq=False)
class Node:
    attr: dict
    bounds: Tuple[int, int, int, int]
    parent: "Optional[Node]" = None
    children: List["Node"] = field(default_factory=list)
    _tree: "Sequence[Node]" = field(default=(), repr=False, compare=False)

    def flag(self, name: str) -> bool:
        return self.attr.get(name) == "true"

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bounds
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def actionable(self) -> bool:
        return self.flag("enabled") and self.area > 0 and (
            self.flag("clickable") or self.flag("checkable")
        )

    def contains(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.bounds
        return x1 <= x < x2 and y1 <= y < y2

    def labels(self) -> List[str]:
        """Collect text/content-desc from self and non-actionable descendants."""
        out: List[str] = []
        queue: List[Node] = [self]
        while queue:
            n = queue.pop(0)
            for key in ("text", "content-desc"):
                v = n.attr.get(key, "").strip()
                if v and v not in out:
                    out.append(v)
            queue.extend(c for c in n.children if not c.actionable)
        return out


def parse(xml: str) -> List[Node]:
    """Parse uiautomator XML string into a flat list of linked Node objects."""
    if not xml or "<hierarchy" not in xml:
        return []
    try:
        start = xml.index("<hierarchy")
        end = xml.rindex(">") + 1
        root = ET.fromstring(xml[start:end])
    except (ValueError, ET.ParseError):
        return []
    nodes: List[Node] = []

    def walk(el: ET.Element, parent: Optional[Node]) -> None:
        m = BOUNDS_RE.fullmatch(el.get("bounds", ""))
        if el.tag != "node" or not m:
            for child in el:
                walk(child, parent)
            return
        node = Node(dict(el.attrib), tuple(map(int, m.groups())), parent)  # type: ignore[arg-type]
        if parent is not None:
            parent.children.append(node)
        nodes.append(node)
        for child in el:
            walk(child, node)

    walk(root, None)
    for node in nodes:
        node._tree = nodes
    return nodes


def to_xml(nodes: Sequence[Node]) -> str:
    """Inverse of :func:`parse` for a complete tree."""
    def render(n: Node) -> str:
        attrs = "".join(f" {k}={quoteattr(v)}" for k, v in n.attr.items())
        return f"<node{attrs}>{''.join(map(render, n.children))}</node>"

    return "<hierarchy>" + "".join(render(n) for n in nodes if n.parent is None) + "</hierarchy>"


def candidates(nodes: Sequence[Node], width: int, height: int) -> List[Node]:
    """Return actionable nodes whose center lies inside screen bounds, sorted top-to-bottom, left-to-right."""
    out = []
    for n in nodes:
        cx, cy = n.center
        if n.actionable and 0 <= cx < width and 0 <= cy < height:
            out.append(n)
    return sorted(out, key=lambda n: (n.bounds[1], n.bounds[0]))


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if ch.isalnum())


def match(target: str, cands: Sequence[Node]) -> List[Node]:
    """Exact normalized label match first; fallback to substring match. Returns all hits at that tier."""
    t = norm(target)
    if not t:
        return []
    exact = [c for c in cands if any(norm(lbl) == t for lbl in c.labels())]
    return exact or [c for c in cands if any(t in norm(lbl) for lbl in c.labels())]


def snap(
    x: int,
    y: int,
    cands: Sequence[Node],
    width: int,
    height: int,
    max_ratio: float = 0.2,
) -> Tuple[Tuple[int, int], Optional[Node]]:
    """Snap pixel point (x, y) to the center of the smallest containing actionable node."""
    inside = [c for c in cands if c.contains(x, y)]
    if not inside:
        return (x, y), None
    best = min(inside, key=lambda c: c.area)
    if best.area > max_ratio * width * height:
        return (x, y), None
    return best.center, best


def to_pixel(point: Sequence[float], width: int, height: int) -> Tuple[int, int]:
    """Convert normalized [0, 1000] point to clamped pixel coordinates."""
    x, y = float(point[0]), float(point[1])
    return (
        min(width - 1, max(0, round(x * width / 1000.0))),
        min(height - 1, max(0, round(y * height / 1000.0))),
    )


def signature(nodes: Sequence[Node], ignore_pkgs: Tuple[str, ...] = ("com.android.systemui",)) -> str:
    """Compute a deterministic structural SHA1 signature of the UI tree."""
    keys = (
        "package",
        "class",
        "resource-id",
        "text",
        "content-desc",
        "bounds",
        "enabled",
        "clickable",
        "checkable",
        "checked",
        "selected",
        "focused",
    )
    h = hashlib.sha1()
    for n in nodes:
        if n.attr.get("package") not in ignore_pkgs:
            h.update(repr([n.attr.get(k, "") for k in keys]).encode("utf-8"))
    return h.hexdigest()


def foreground_package(
    nodes: Sequence[Node],
    ignore_pkgs: Tuple[str, ...] = ("com.android.systemui", ""),
) -> str:
    """Infer the dominant foreground Android package name from parsed nodes."""
    counts: dict = {}
    for n in nodes:
        pkg = n.attr.get("package", "")
        if pkg not in ignore_pkgs:
            counts[pkg] = counts.get(pkg, 0) + 1
    if not counts:
        return ""
    return max(counts, key=lambda k: counts[k])


def extract_page_texts(
    nodes: Sequence[Node],
    ignore_pkgs: Tuple[str, ...] = ("com.android.systemui",),
    max_items: int = 40,
) -> List[str]:
    """Extract deduplicated visible text/content-desc snippets from the current screen (treated as untrusted data)."""
    seen = set()
    out: List[str] = []
    for n in nodes:
        if n.attr.get("package") in ignore_pkgs:
            continue
        for key in ("text", "content-desc"):
            val = n.attr.get(key, "").strip()
            if val and val not in seen:
                seen.add(val)
                out.append(val)
                if len(out) >= max_items:
                    return out
    return out
