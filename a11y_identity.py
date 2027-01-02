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
    descendant_labels: Tuple[str, ...] = ()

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
        for lbl in self.descendant_labels:
            if lbl:
                keys.append("child:" + lbl)
        return tuple(keys)

    def action_labels(self) -> Tuple[str, ...]:
        labels = []
        for val in (self.text, self.content_desc, self.hint, *self.descendant_labels):
            if val and val not in labels:
                labels.append(val)
        return tuple(labels)


def _label(node: Optional[Node]) -> str:
    if node is None:
        return ""
    return (node.attr.get("text") or node.attr.get("content-desc") or "").strip()


def _node_descendant_labels(node: Node) -> Tuple[str, ...]:
    own = {
        node.attr.get("text", "").strip(),
        node.attr.get("content-desc", "").strip(),
        node.attr.get("hint", "").strip(),
    }
    return tuple(lbl for lbl in node.labels() if lbl and lbl not in own)


def _node_action_labels(node: Node) -> Tuple[str, ...]:
    labels = []
    for val in (
        node.attr.get("text", "").strip(),
        node.attr.get("content-desc", "").strip(),
        node.attr.get("hint", "").strip(),
        *_node_descendant_labels(node),
    ):
        if val and val not in labels:
            labels.append(val)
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
        descendant_labels=_node_descendant_labels(node),
    )


def _field_conflict(old: str, new: str) -> bool:
    return bool(old and new and old != new)


def _labels_compatible(identity: ControlIdentity, node: Node) -> bool:
    """All overlapping action fields and captured descendant labels must agree."""
    live_text = node.attr.get("text", "").strip()
    live_desc = node.attr.get("content-desc", "").strip()
    live_hint = node.attr.get("hint", "").strip()
    if _field_conflict(identity.text, live_text):
        return False
    if _field_conflict(identity.content_desc, live_desc):
        return False
    if _field_conflict(identity.hint, live_hint):
        return False
    wanted = identity.action_labels()
    live = _node_action_labels(node)
    if identity.descendant_labels and not all(lbl in live for lbl in identity.descendant_labels):
        return False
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


_CHROME_CONTENT = frozenset({
    "首页", "搜索", "我", "消息", "关注", "朋友", "返回", "关闭", "我知道了",
    "设置", "取消", "确定", "允许", "拒绝",
})
_GENERIC_CONTAINER_LABELS = frozenset({
    "视频", "直播", "推荐", "发现", "同城", "商城", "列表", "页面", "内容",
    "[redacted]", "[phone]", "[email]", "[id]", "[input]",
    "[account_id]", "[location]",
})
_ACTION_CONTENT = ("收藏", "点赞", "评论", "分享", "关注", "按钮", "未选中", "已选中")


@dataclass(frozen=True)
class ContentIdentity:
    package: str
    title: str
    author: str
    body: str
    container_id: str

    def known(self) -> bool:
        # resource-id / container id alone cannot prove content identity.
        return bool(self.title or self.author or self.body)

    def same_as(self, other: "ContentIdentity") -> bool:
        if not self.known() or not other.known():
            return False
        if self.package and other.package and self.package != other.package:
            return False
        if self.container_id and other.container_id and self.container_id != other.container_id:
            return False
        # Core content fields must match without cross-field mismatches; container_id
        # can veto a mismatch but never positively prove same content.
        if (self.title or other.title) and self.title != other.title:
            return False
        if (self.author or other.author) and self.author != other.author:
            return False
        if (self.body or other.body) and self.body != other.body:
            return False
        return bool(
            (self.title and self.title == other.title)
            or (self.author and self.author == other.author)
            or (self.body and self.body == other.body)
        )


def _content_label(node: Node) -> str:
    return (node.attr.get("text") or node.attr.get("content-desc") or "").strip()


def _is_action_or_chrome(label: str) -> bool:
    if not label or label in _CHROME_CONTENT or label in _GENERIC_CONTAINER_LABELS:
        return True
    return any(token in label for token in _ACTION_CONTENT)


def snapshot_content(nodes: Sequence[Node], expected_pkg: str = "") -> ContentIdentity:
    """Bind the visible content item. resource-id/bounds/scroll chrome are not enough."""
    pkg = expected_pkg or foreground_package(nodes) or ""
    title = ""
    author = ""
    body = ""
    container_id = ""
    for node in nodes:
        if node.area <= 0:
            continue
        if pkg and node.attr.get("package", "") not in ("", pkg):
            continue
        label = _content_label(node)
        rid = node.attr.get("resource-id", "").strip()
        cls = node.attr.get("class", "")
        list_container = (
            node.flag("scrollable") or "Recycler" in cls or "ViewPager" in cls
        )
        if not container_id and rid and not list_container and (
            rid.endswith("/content") or rid.endswith(":id/content")
            or rid.endswith("/note") or "content" in rid.lower()
        ):
            container_id = rid
        if list_container or node.flag("editable") or "EditText" in cls:
            continue
        if not label or _is_action_or_chrome(label):
            continue
        if not author and (label.startswith("@") or label.startswith("作者")):
            author = label
            continue
        if not node.flag("clickable") and not title:
            title = label
            continue
        if not node.flag("clickable") and label != title and len(label) > len(body):
            body = label
            continue
        if node.flag("clickable") and not title and len(label) >= 2:
            title = label
    return ContentIdentity(pkg, title, author, body, container_id)


def require_same_content(
    before: Sequence[Node],
    after: Sequence[Node],
    *,
    expected_pkg: str = "",
) -> ContentIdentity:
    left = snapshot_content(before, expected_pkg)
    right = snapshot_content(after, expected_pkg)
    if not left.known() or not right.known():
        raise RelocateError("content_unknown")
    if not left.same_as(right):
        raise RelocateError("content_changed")
    if expected_pkg and right.package and right.package != expected_pkg:
        raise RelocateError("package_mismatch")
    return left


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
    if not hits:
        conflict_hits = [
            n for n in pool
            if identity.action_labels()
            and not _labels_compatible(identity, n)
            and (
                (identity.resource_id and n.attr.get("resource-id", "") == identity.resource_id)
                or n.bounds == identity.bounds
            )
        ]
        if conflict_hits:
            raise RelocateError("semantic_conflict", candidates=len(conflict_hits))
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


def _is_strip(node: Node, screen: Optional[Tuple[int, int]]) -> bool:
    """Horizontal tab bar, carousel, dropdown or other container that is never the main vertical scroll."""
    if node.attr.get("class", "").endswith(("HorizontalScrollView", "Spinner")):
        return True
    left, top, right, bottom = node.bounds
    width, height = right - left, bottom - top
    if screen is not None:
        if height < 0.25 * screen[1]:
            return True
        width = min(width, screen[1])  # in landscape a full-screen list is wider than it is tall
    return height < width * 0.5


def _is_ancestor(outer: Node, inner: Node) -> bool:
    cur = inner.parent
    while cur is not None and cur is not outer:
        cur = cur.parent
    return cur is not None


def _drop_same_bounds_wrappers(pool: Sequence[Node]) -> List[Node]:
    """Of nested containers with identical bounds (a pager around its list), keep the innermost."""
    return [
        n for n in pool
        if not any(other.bounds == n.bounds and _is_ancestor(n, other) for other in pool if other is not n)
    ]


def has_same_bounds_scroll(nodes: Sequence[Node], target: Node) -> bool:
    """Would package + bounds alone match more than ``target`` on the phone?"""
    return any(
        n is not target and n.bounds == target.bounds and n.flag("enabled") and n.flag("scrollable")
        and n.attr.get("package") == target.attr.get("package")
        for n in nodes
    )


def can_scroll_outward(nodes: Sequence[Node], target: Node) -> bool:
    """Is ``target`` a pager nested in another scrollable with the same bounds?

    A pager may turn sideways, like the photos of a post inside the feed, so the container around it
    is worth a try. A list is never left: the pager around it would switch tabs at the list's end.
    """
    return "Pager" in target.attr.get("class", "").rpartition(".")[2] and any(
        n.bounds == target.bounds and n.flag("enabled") and n.flag("scrollable")
        and n.attr.get("package") == target.attr.get("package") and _is_ancestor(n, target)
        for n in nodes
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

    Of nested containers with identical bounds the innermost is used, e.g. the list inside a
    ViewPager. Containers with identical bounds that are not nested stay ambiguous.
    A strictly inner container may be chosen when it is unique.
    Without ``label`` or ``bounds``, tab bars, dropdowns and other strips are never the main
    scroll, even when nothing else on the screen can scroll.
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
    if bounds is None and not label:
        pool = [n for n in pool if not _is_strip(n, screen)]
        if not pool:
            raise RelocateError("target_missing")
    pool = _drop_same_bounds_wrappers(pool)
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
        "descendant_labels": list(identity.descendant_labels),
    }


def content_dict(identity: ContentIdentity) -> Dict:
    return {
        "package": identity.package,
        "title": identity.title,
        "author": identity.author,
        "body": identity.body,
        "container_id": identity.container_id,
        "known": identity.known(),
    }
