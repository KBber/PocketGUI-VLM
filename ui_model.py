"""Semantic Element view over ui_tree.Node: cross-frame identity, explainable ranking, and interactive fingerprint."""

import hashlib
import json
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

from ui_tree import Node, norm


@dataclass(frozen=True)
class Element:
    key: str                                 # Cross-frame identity (coordinate-independent)
    package: str
    role: str                                # button / input / toggle / list
    label: str                               # Own + non-actionable descendant labels
    row: str                                 # Nearest ancestor row context
    rid: str                                 # Tail of resource-id
    bounds: Tuple[int, int, int, int]
    state: Optional[bool]                    # Tri-state for toggles (True/False), None otherwise
    node: Node                               # Underlying ui_tree.Node reference

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return (x1 + x2) // 2, (y1 + y2) // 2


def _ancestors(node: Node) -> Iterator[Node]:
    cur = node.parent
    while cur is not None:
        yield cur
        cur = cur.parent


def static_texts(nodes: Sequence[Node]) -> Iterator[Tuple[Node, str]]:
    """Yield (node, text) for texts outside clickable rows (preserves MIUI/HyperOS action_bar_title headers)."""
    for n in nodes:
        rid = n.attr.get("resource-id", "").split("/")[-1]
        is_action_bar_title = rid.startswith("action_bar_title")
        if not is_action_bar_title and (n.actionable or any(a.actionable for a in _ancestors(n))):
            continue
        for k in ("text", "content-desc"):
            v = n.attr.get(k, "").strip()
            if v:
                yield n, v


def _role(node: Node) -> Optional[str]:
    cls = node.attr.get("class", "")
    if node.flag("scrollable"):
        return "list"
    if cls.endswith("EditText"):
        return "input"
    if node.flag("checkable"):
        return "toggle"
    if node.actionable:
        return "button"
    return None


def build(nodes: Sequence[Node], width: int, height: int) -> List[Element]:
    """Build semantic Element list from parsed ui_tree.Node sequence."""
    out: List[Element] = []
    seen: dict = {}
    for n in nodes:
        role = _role(n)
        if not role:
            continue
        if not n.flag("enabled") and n.attr.get("enabled") is not None:
            continue
        x1, y1, x2, y2 = n.bounds
        if n.area <= 0 or x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
            continue

        own_labels = n.labels()
        label = "" if role == "list" else " / ".join(own_labels)[:60]
        row = ""
        for a in _ancestors(n):
            if a.bounds[3] - a.bounds[1] > 0.15 * height:
                break
            extra = [s for s in a.labels() if s not in own_labels]
            if extra:
                row = " / ".join(extra)[:60]
                break

        rid = n.attr.get("resource-id", "").split("/")[-1]
        pkg = n.attr.get("package", "")
        anc_path = ".".join(a.attr.get("resource-id", "").split("/")[-1] for a in list(_ancestors(n))[:3])
        base = hashlib.sha1(
            "|".join((pkg, role, rid, anc_path, norm(label), norm(row))).encode("utf-8")
        ).hexdigest()[:10]
        seen[base] = seen.get(base, 0) + 1
        state = n.flag("checked") if role == "toggle" else None
        out.append(Element(f"{base}#{seen[base]}", pkg, role, label, row, rid, n.bounds, state, n))
    return out


def score_element(e: Element, hints: Sequence[str]) -> float:
    """
    Explainable grounding score:
      - 1.00: exact own label match
      - 0.90: exact row label match for toggle or unlabeled control
      - 0.55: substring match in own label (never meets >=0.90 direct L1 auto-execute threshold)
      - 0.50: resource-id token match
      - 0.40: row context match
    """
    best = 0.0
    own = {norm(p) for p in e.label.split(" / ") if norm(p)}
    row = {norm(p) for p in e.row.split(" / ") if norm(p)}
    rid_n = norm(e.rid)
    for raw_h in hints:
        h = norm(raw_h)
        if not h:
            continue
        if h in own:
            s = 1.0
        elif h in row and (e.role == "toggle" or not e.label):
            s = 0.9
        elif any(h in p for p in own):
            s = 0.55
        elif rid_n and h in rid_n:
            s = 0.5
        elif any(h in r for r in row):
            s = 0.4
        else:
            s = 0.0
        if s > best:
            best = s
    return best


def rank_elements(elements: Sequence[Element], hints: Sequence[str], k: int = 12) -> List[Element]:
    """Rank non-list interactive elements by descending score, then top-to-bottom, left-to-right."""
    pool = [e for e in elements if e.role != "list"]
    return sorted(pool, key=lambda e: (-score_element(e, hints), e.bounds[1], e.bounds[0]))[:k]


def compact_elements(elements: Sequence[Element]) -> str:
    """Compact one-line-per-element representation for text LLM selection (JSON-escaped, no coords)."""
    flag = {True: "on", False: "off", None: ""}
    lines = []
    for i, e in enumerate(elements):
        line = f"{i} {e.role} {json.dumps(e.label or e.rid, ensure_ascii=False)}"
        if e.row:
            line += f" row={json.dumps(e.row, ensure_ascii=False)}"
        if flag[e.state]:
            line += f" {flag[e.state]}"
        lines.append(line)
    return "\n".join(lines)


def interactive_fingerprint(
    nodes: Sequence[Node],
    width: int,
    height: int,
    ignore_pkgs: Tuple[str, ...] = ("com.android.systemui",),
) -> str:
    """
    Fingerprint of interactive elements only (role, package, rid, label, row, state, bounds).
    Insensitive to ticking static text (e.g. download percentage or clock), sensitive to control shifts/dialogs.
    """
    h = hashlib.sha1()
    for e in build(nodes, width, height):
        if e.package in ignore_pkgs:
            continue
        h.update(repr((e.package, e.role, e.rid, e.label, e.row, e.state, e.bounds)).encode("utf-8"))
    return h.hexdigest()
