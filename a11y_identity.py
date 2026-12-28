"""Generic control relocation for the accessibility bridge.

Matching uses package, resource-id, class, text, content-desc, bounds, parent and
nearby context. A shared resource-id never overrides a semantic conflict, and
stale coordinates alone never authorize a click.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ui_tree import Node, foreground_package


class RelocateError(RuntimeError):
    def __init__(self, reason: str, *, candidates: int = 0):
        super().__init__(reason)
        self.reason = reason
        self.candidates = candidates


@dataclass(frozen=True)
class ControlIdentity:
    package: str
    resource_id: str
    class_name: str
    text: str
    content_desc: str
    hint: str
    bounds: Tuple[int, int, int, int]
    parent_resource_id: str
    parent_label: str
    clickable: bool
    editable: bool
    scrollable: bool

    def semantic_keys(self) -> Tuple[str, ...]:
        keys = []
        if self.resource_id:
            keys.append("rid:" + self.resource_id)
        if self.text:
            keys.append("text:" + self.text)
        if self.content_desc:
            keys.append("desc:" + self.content_desc)
        if self.hint:
            keys.append("hint:" + self.hint)
        return tuple(keys)

    def action_labels(self) -> Tuple[str, ...]:
        labels = []
        if self.text:
            labels.append(self.text)
        if self.content_desc:
            labels.append(self.content_desc)
        if self.hint:
            labels.append(self.hint)
        return tuple(labels)


def _label(node: Optional[Node]) -> str:
    if node is None:
        return ""
    return (node.attr.get("text") or node.attr.get("content-desc") or "").strip()


def _node_action_labels(node: Node) -> Tuple[str, ...]:
    labels = []
    text = node.attr.get("text", "").strip()
    desc = node.attr.get("content-desc", "").strip()
    hint = node.attr.get("hint", "").strip()
    if text:
        labels.append(text)
    if desc:
        labels.append(desc)
    if hint and hint not in labels:
        labels.append(hint)
    return tuple(labels)


def snapshot_identity(node: Node) -> ControlIdentity:
    parent = node.parent
    return ControlIdentity(
        package=node.attr.get("package", ""),
        resource_id=node.attr.get("resource-id", ""),
        class_name=node.attr.get("class", ""),
        text=node.attr.get("text", "").strip(),
        content_desc=node.attr.get("content-desc", "").strip(),
        hint=node.attr.get("hint", "").strip(),
        bounds=node.bounds,
        parent_resource_id=(parent.attr.get("resource-id", "") if parent is not None else ""),
        parent_label=_label(parent),
        clickable=node.flag("clickable"),
        editable=node.flag("editable") or "EditText" in node.attr.get("class", ""),
        scrollable=node.flag("scrollable"),
    )


def _labels_compatible(identity: ControlIdentity, node: Node) -> bool:
    wanted = identity.action_labels()
    live = _node_action_labels(node)
    if not wanted:
        return True
    return any(label in live for label in wanted)


def _same_semantics(identity: ControlIdentity, node: Node) -> bool:
    """Require action labels to agree. resource-id alone cannot override a conflict."""
    rid_equal = bool(identity.resource_id) and node.attr.get("resource-id", "") == identity.resource_id
    if identity.resource_id and node.attr.get("resource-id", "") and not rid_equal:
        return False
    if identity.action_labels():
        if not _labels_compatible(identity, node):
            return False
        return True
    return rid_equal


def relocate(
    identity: ControlIdentity,
    nodes: Sequence[Node],
    *,
    expected_pkg: str = "",
    require_clickable: bool = False,
    require_editable: bool = False,
    require_scrollable: bool = False,
) -> Node:
    """Return the unique live node matching ``identity``. Never falls back to old bounds."""
    if not identity.semantic_keys():
        raise RelocateError("missing_identity")
    pkg = expected_pkg or identity.package
    pool = [
        n for n in nodes
        if n.area > 0 and n.attr.get("package", "") == pkg and n.flag("enabled")
    ]
    if expected_pkg:
        live_pkg = foreground_package(nodes)
        if live_pkg and live_pkg != expected_pkg:
            raise RelocateError("package_mismatch")
    if identity.resource_id and identity.action_labels():
        rid_hits = [n for n in pool if n.attr.get("resource-id", "") == identity.resource_id]
        if rid_hits and not any(_labels_compatible(identity, n) for n in rid_hits):
            raise RelocateError("semantic_conflict", candidates=len(rid_hits))
    hits = [n for n in pool if _same_semantics(identity, n)]
    if identity.class_name:
        class_hits = [n for n in hits if n.attr.get("class", "") == identity.class_name]
        if class_hits:
            hits = class_hits
    if identity.parent_resource_id:
        parent_hits = [
            n for n in hits
            if n.parent is not None and n.parent.attr.get("resource-id", "") == identity.parent_resource_id
        ]
        if parent_hits:
            hits = parent_hits
    elif identity.parent_label:
        parent_hits = [n for n in hits if _label(n.parent) == identity.parent_label]
        if len(parent_hits) == 1:
            hits = parent_hits
    if require_clickable:
        hits = [n for n in hits if n.flag("clickable")]
    if require_editable:
        hits = [n for n in hits if n.flag("editable") or "EditText" in n.attr.get("class", "")]
    if require_scrollable:
        hits = [n for n in hits if n.flag("scrollable")]
    if not hits:
        raise RelocateError("target_missing")
    if len(hits) != 1:
        raise RelocateError("ambiguous_target", candidates=len(hits))
    chosen = hits[0]
    if chosen.flag("password"):
        raise RelocateError("password_blocked")
    if identity.action_labels() and not _labels_compatible(identity, chosen):
        raise RelocateError("semantic_conflict")
    return chosen


def _contains(outer: Node, inner: Node) -> bool:
    return (
        outer.bounds[0] <= inner.bounds[0]
        and outer.bounds[1] <= inner.bounds[1]
        and outer.bounds[2] >= inner.bounds[2]
        and outer.bounds[3] >= inner.bounds[3]
        and outer.bounds != inner.bounds
    )


def resolve_main_scroll(
    nodes: Sequence[Node],
    expected_pkg: str = "",
    *,
    bounds: Optional[Tuple[int, int, int, int]] = None,
    label: str = "",
    screen: Optional[Tuple[int, int]] = None,
) -> Node:
    """Pick the unique main scroll container, or raise RelocateError.

    Nested pagers with identical bounds stay ambiguous unless ``label`` uniquely
    identifies one. A strictly inner container may be chosen when it is unique.
    """
    pkg = expected_pkg or foreground_package(nodes)
    scrollables = [
        n for n in nodes
        if n.attr.get("package") == pkg and n.flag("enabled") and n.flag("scrollable") and n.area > 0
    ]
    if not scrollables:
        raise RelocateError("target_missing")
    pool = list(scrollables)
    if bounds is not None:
        pool = [n for n in pool if n.bounds == bounds]
        if not pool:
            raise RelocateError("target_missing")
    if label:
        labelled = [
            n for n in pool
            if label in (
                n.attr.get("text", "").strip(),
                n.attr.get("content-desc", "").strip(),
            ) or label in n.labels()
        ]
        if not labelled:
            raise RelocateError("target_missing")
        pool = labelled
    if len(pool) > 1:
        inner = [n for n in pool if not any(_contains(n, other) for other in pool if other is not n)]
        if len(inner) == 1:
            pool = inner
        elif screen is not None:
            width, height = screen
            covering = [
                n for n in pool
                if n.bounds[2] - n.bounds[0] >= width * 0.8
                and n.bounds[3] - n.bounds[1] >= height * 0.5
            ]
            if len(covering) == 1:
                pool = covering
    if len(pool) != 1:
        raise RelocateError("ambiguous_target", candidates=len(pool))
    return pool[0]


def identity_dict(identity: ControlIdentity) -> Dict:
    return {
        "package": identity.package,
        "resource_id": identity.resource_id,
        "class": identity.class_name,
        "text": identity.text,
        "content_desc": identity.content_desc,
        "hint": identity.hint,
        "bounds": list(identity.bounds),
        "parent_resource_id": identity.parent_resource_id,
        "parent_label": identity.parent_label,
        "clickable": identity.clickable,
        "editable": identity.editable,
        "scrollable": identity.scrollable,
    }
