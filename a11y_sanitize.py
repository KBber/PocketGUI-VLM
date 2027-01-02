"""Desensitize accessibility trees and JSON records. A sanitized=true flag is not enough."""

import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

SCHEMA_VERSION = "b04_real_tree_v1"
REDACTED = "[redacted]"
ACCOUNT_ID = "[account_id]"
LOCATION = "[location]"
SAFE_INPUT_VALUES = frozenset({"", REDACTED, "[phone]", "[email]", "[id]", "[input]", ACCOUNT_ID, LOCATION})

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IDCARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_SAFE_VAL = (
    r"""(?:\\?["']?(?:true|false|null|\[redacted\]|\[phone\]|\[email\]|\[id\]|\[input\]|\[account_id\]|\[location\])\\?["']?"""
    r"""|\\?["']\\?["'])(?=$|[\s,}\]>])"""
)
_VAL_ATOM = r"""(?:\\?"(?:[^"\\]|\\.)*\\?"|\\?'(?:[^'\\]|\\.)*\\?'|[^\s,}\]>]+)"""
_TOKEN_KEYS = r"password|passwd|pwd|token|secret|cookie|authorization"
_ACCOUNT_KEYS = r"账号|帐号|用户名|昵称"
_PRIVATE_KEYS = r"私信|私人消息|聊天内容"
_TOKENISH = re.compile(
    rf"""(?i)((?:\\?"(?:{_TOKEN_KEYS})\\?"\s*[:=]\s*|\\?'(?:{_TOKEN_KEYS})\\?'\s*[:=]\s*|(?<![\w"'-])(?:{_TOKEN_KEYS})\s*[:=]\s*))(?!{_SAFE_VAL}){_VAL_ATOM}"""
)
_ACCOUNT = re.compile(
    rf"""((?:\\?"(?:{_ACCOUNT_KEYS})\\?"\s*[:：]\s*|\\?'(?:{_ACCOUNT_KEYS})\\?'\s*[:：]\s*|(?<!["'])(?:{_ACCOUNT_KEYS})\s*[:：]\s*))(?!{_SAFE_VAL}){_VAL_ATOM}"""
)
_PRIVATE = re.compile(
    rf"""((?:\\?"(?:{_PRIVATE_KEYS})\\?"\s*[:：]\s*|\\?'(?:{_PRIVATE_KEYS})\\?'\s*[:：]\s*|(?<!["'])(?:{_PRIVATE_KEYS})(?:[:：]\s*|\s+)))(?!{_SAFE_VAL}){_VAL_ATOM}"""
)
# --- account IDs and weather locations ---------------------------------------------------
# Neither is private by shape alone. An account ID is a plain number until something nearby says
# account, cloud, member or ID; a district name is only a location when weather sits next to it.
_PLACEHOLDER = re.compile(r"\[[a-z_]+\]")  # "[account_id]" must not itself read as account context
_ACCOUNT_WORDS = (
    r"(?:[账帐][号户]|云(?:服务|空间|盘|同步|备份)|会员"
    r"|(?<![A-Za-z])(?:accounts?|members?|i?cloud|user[ _]?id|uid|id)(?![A-Za-z]))"
)
_ACCOUNT_CONTEXT = re.compile(_ACCOUNT_WORDS, re.IGNORECASE)
_BARE_ID = re.compile(r"\d{7,15}")
# The same number inside one string: "ID: 1234567890" or "1234567890 | 云服务". Counts carry a unit.
_LONG_NUMBER = r"(?<![\d.])\d{7,15}(?!\d|\.\d|\s*[万亿人次条个元])"
_INLINE_ID = re.compile(
    rf"(?P<head>{_ACCOUNT_WORDS}[^\d\n]{{0,8}}){_LONG_NUMBER}"
    rf"|{_LONG_NUMBER}(?P<tail>[\s,，|·/]{{1,3}}{_ACCOUNT_WORDS})",
    re.IGNORECASE,
)

_CJK = r"\u4e00-\u9fff"
_PLACE = rf"(?:[{_CJK}]{{1,6}}(?:市|区|县|州|旗|镇|乡|街道)\s?){{0,3}}[{_CJK}]{{1,6}}(?:市|区|县|州|旗|镇|乡|街道)"
_TEMPERATURE = r"(?<!\d)-?\d{1,2}\s*(?:°|℃|度)"
_WEATHER = (
    rf"(?:(?:晴朗?|多云|阴天?|(?:小|中|大|暴|阵|雷阵|冻|雨夹)?[雨雪]|[雾霾]|浮尘|扬沙|沙尘暴?|大风|台风)"
    rf"(?=转|到|间|$|[^{_CJK}])|天气|气温|空气质量|{_TEMPERATURE})"
)
_WEATHER_CONTEXT = re.compile(rf"(?<![{_CJK}]){_WEATHER}|天气|空气质量")
_FILLER = rf"[^{_CJK}A-Za-z\n]"
_PLACE_WEATHER = re.compile(rf"(?P<place>{_PLACE})(?={_FILLER}{{0,8}}(?:(?:今天|今日|现在|当前|实时){_FILLER}{{0,4}})?{_WEATHER})")
_WEATHER_PLACE = re.compile(rf"(?P<head>(?<![{_CJK}]){_WEATHER}{_FILLER}{{1,8}})(?P<place>{_PLACE})(?![{_CJK}])")
_BARE_PLACE = re.compile(_PLACE)
# Everyday words with a place suffix. Whole words only: 盐城市 and 成都市 are real cities.
_NOT_A_PLACE = re.compile(
    r"(?:热门|切换|添加|选择|当前|全部|其他)?(?:城市|地区|社区|小区|景区|市区|城区)|都市|上市|门市"
    rf"|[{_CJK}]*(?:专区|时区|分区|评论区|讨论区|超市|股市|夜市|楼市)"
)


def _redact_place(match: re.Match) -> str:
    if _NOT_A_PLACE.fullmatch(match.group("place")):
        return match.group(0)
    return (match.groupdict().get("head") or "") + LOCATION


def _weather_windows(text: str, pad: int = 56) -> List[Tuple[int, int]]:
    windows: List[Tuple[int, int]] = []
    n = len(text)
    for m in _WEATHER_CONTEXT.finditer(text):
        s, e = max(0, m.start() - pad), min(n, m.end() + pad)
        if windows and s <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], e))
        else:
            windows.append((s, e))
    return windows


def _redact_ids_and_places(text: str) -> str:
    out = _INLINE_ID.sub(lambda m: (m.group("head") or "") + ACCOUNT_ID + (m.group("tail") or ""), text)
    windows = _weather_windows(out)
    if not windows:
        return out
    parts: List[str] = []
    pos = 0
    for s, e in windows:
        if pos < s:
            parts.append(out[pos:s])
        chunk = out[s:e]
        parts.append(_WEATHER_PLACE.sub(_redact_place, _PLACE_WEATHER.sub(_redact_place, chunk)))
        pos = e
    if pos < len(out):
        parts.append(out[pos:])
    return "".join(parts)


_SENSITIVE_KEYS = frozenset({
    "password", "passwd", "pwd", "token", "secret", "cookie", "authorization",
    "credential", "credentials", "account", "username", "user_name", "nickname",
    "phone", "mobile", "tel", "private_message", "private_messages", "dm",
    "dm_content", "chat", "chat_content", "message_content", "input_content",
    "typed_text", "search_text", "text_before", "text_after",
})
_XML_SECRET_ATTRS = ("text", "content-desc", "hint")
_NODE_MARKERS = (
    "password", "editable", "class", "class_name", "clickable", "focused",
    "scrollable", "hint", "content-desc", "content_desc", "resource-id", "resource_id",
)
_METADATA_MARKERS = (
    "tree_kind", "expected_package", "candidates", "search_text", "content_identity",
    "state_diff", "verified_success", "before_kind", "after_kind", "kinds", "known",
    "before_signature", "after_signature", "node_count", "content_count",
)
_NODE_TEXT_KEYS = ("text", "content-desc", "content_desc", "hint", "label")
_NODE_INPUT_KEYS = ("text", "value")


def pii_hits(text: str) -> List[str]:
    hits = []
    blob = text or ""
    if _PHONE.search(blob):
        hits.append("phone")
    if _EMAIL.search(blob):
        hits.append("email")
    if _IDCARD.search(blob):
        hits.append("idcard")
    if _TOKENISH.search(blob):
        hits.append("credential")
    if _ACCOUNT.search(blob) or _PRIVATE.search(blob):
        hits.append("private")
    if _INLINE_ID.search(blob):
        hits.append("account_id")
    if any(
        not _NOT_A_PLACE.fullmatch(m.group("place"))
        for s, e in _weather_windows(blob)
        for pattern in (_PLACE_WEATHER, _WEATHER_PLACE)
        for m in pattern.finditer(blob[s:e])
    ):
        hits.append("location")
    return hits


def _replace_secret_value(match: re.Match) -> str:
    prefix = match.group(1)
    val = match.group(0)[len(prefix):]
    if val.startswith('\\"') and val.endswith('\\"'):
        return f'{prefix}\\"{REDACTED}\\"'
    if val.startswith('"') and val.endswith('"'):
        return f'{prefix}"{REDACTED}"'
    if val.startswith("'") and val.endswith("'"):
        return f"{prefix}'{REDACTED}'"
    return f"{prefix}{REDACTED}"


def redact_text(text: str) -> str:
    out = text or ""
    out = _PHONE.sub("[phone]", out)
    out = _EMAIL.sub("[email]", out)
    out = _IDCARD.sub("[id]", out)
    out = _TOKENISH.sub(_replace_secret_value, out)
    out = _ACCOUNT.sub(_replace_secret_value, out)
    out = _PRIVATE.sub(_replace_secret_value, out)
    return _redact_ids_and_places(out)


class _Label:
    """One XML or JSON node reduced to what context checks need. `ref` holds the original."""

    def __init__(self, ref: Any, slots: Dict[Any, str], rid: str = "", window: Optional[int] = None):
        self.ref = ref
        self.slots = slots  # attribute or key -> string
        self.rid = rid
        self.window = window  # how many labelled siblings count as near; None means all
        self.parent: Optional["_Label"] = None
        self.siblings: List["_Label"] = [self]
        self.children: List["_Label"] = []

    def adopt(self, group: List["_Label"]) -> None:
        for child in group:
            child.parent, child.siblings = self, group
        self.children.extend(group)

    def own(self) -> List[str]:
        """Labels, plus the readable end of the resource-id ("app:id/account_no" -> "account no")."""
        rid = self.rid.rpartition("/")[2].replace("_", " ")
        return [v for v in (*self.slots.values(), rid) if v]

    def texts(self, depth: int = 3) -> List[str]:
        out = self.own()
        if depth:
            for child in self.children:
                out += child.texts(depth - 1)
        return out

    def labelled(self) -> bool:
        return any(v.strip() for v in self.slots.values()) or any(c.labelled() for c in self.children)

    def near(self, window: Optional[int]) -> List["_Label"]:
        at = next(i for i, s in enumerate(self.siblings) if s is self)
        before = [s for s in self.siblings[:at] if s.labelled()]
        after = [s for s in self.siblings[at + 1:] if s.labelled()]
        if window is None:
            return before + after
        return before[-window:] + after[:window]


def _nearby(node: _Label) -> List[str]:
    """Texts that say what `node` is about: itself, its container, and the labels around it.

    Wrappers holding nothing else are looked through. One further container is then checked, where
    only the rows directly before and after count.
    """
    out = node.own()
    cur, level = node, 0
    while cur.parent is not None and level < 2:
        near = cur.near(cur.window if level == 0 else 1)
        out += cur.parent.own()
        for sibling in near:
            out += sibling.texts()
        if near or any(v.strip() for v in cur.parent.slots.values()):
            level += 1
        cur = cur.parent
    return [_PLACEHOLDER.sub(" ", v) for v in out]


def _context_leaks(roots: List[_Label]) -> List[Tuple[Any, Any, str]]:
    """(ref, slot, placeholder) for each bare value that only its surroundings make private."""
    leaks = []
    stack = list(roots)
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        for slot, raw in node.slots.items():
            value = raw.strip()
            if _BARE_ID.fullmatch(value):
                context, placeholder = _ACCOUNT_CONTEXT, ACCOUNT_ID
            elif _BARE_PLACE.fullmatch(value) and not _NOT_A_PLACE.fullmatch(value):
                context, placeholder = _WEATHER_CONTEXT, LOCATION
            else:
                continue
            if any(context.search(text) for text in _nearby(node)):
                leaks.append((node.ref, slot, placeholder))
    return leaks


def _xml_labels(el: ET.Element) -> _Label:
    label = _Label(el, {a: el.get(a) or "" for a in _XML_SECRET_ATTRS}, el.get("resource-id") or "")
    label.adopt([_xml_labels(child) for child in el])
    return label


# Lists other than `children` may be a whole flattened screen, so only close neighbours are related.
_FLAT_WINDOW = 3


def _json_labels(value: Any, window: Optional[int] = None) -> _Label:
    """Dicts and lists only. A list of plain strings is a group of labels held by the list itself."""
    if isinstance(value, dict):
        rid = value.get("resource-id") or value.get("resource_id") or ""
        label = _Label(
            value, {k: value[k] for k in _NODE_TEXT_KEYS if isinstance(value.get(k), str)},
            rid if isinstance(rid, str) else "", window,
        )
        for key, item in value.items():
            if isinstance(item, dict):
                label.adopt([_json_labels(item)])
            elif isinstance(item, (list, tuple)):
                label.adopt(_json_group(item, None if key == "children" else _FLAT_WINDOW))
        return label
    label = _Label(value, {}, "", window)
    label.adopt(_json_group(value, _FLAT_WINDOW))
    return label


def _json_group(items: Any, window: Optional[int]) -> List[_Label]:
    group = []
    for i, item in enumerate(items):
        if isinstance(item, (dict, list, tuple)):
            group.append(_json_labels(item, window))
        elif isinstance(item, str) and "<hierarchy" not in item:
            group.append(_Label(items, {i: item}, "", window))
    return group


def _redact_context(value: Any) -> Any:
    """Copy of a JSON value with context-dependent leaks replaced."""
    if not isinstance(value, (dict, list, tuple)):
        return value
    found = {(id(ref), slot): new for ref, slot, new in _context_leaks([_json_labels(value)])}
    if not found:
        return value

    def copy(item: Any) -> Any:
        if isinstance(item, dict):
            return {k: found.get((id(item), k)) or copy(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [found.get((id(item), i)) or copy(v) for i, v in enumerate(item)]
        return item

    return copy(value)


def _xml_escape(value: str) -> str:
    return escape(value, {'"': "&quot;"})


def _truthy(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str) and value.strip().lower() == "true":
        return True
    return False


_RECORD_MARKERS = (
    "schema_version", "sanitized", "goal", "target_action", "raw_xml", "episode_id",
)


def _is_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, str) and value.strip().lower() in ("true", "false", ""):
        return True
    return False


def _looks_like_node(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if any(key in value for key in _RECORD_MARKERS):
        return False
    if any(key in value for key in _METADATA_MARKERS):
        return False
    return any(key in value for key in _NODE_MARKERS)


def _node_is_password(node: Dict) -> bool:
    return _truthy(node.get("password"))


def _node_is_input(node: Dict) -> bool:
    cls = str(node.get("class") or node.get("class_name") or "")
    return _truthy(node.get("editable")) or "EditText" in cls


def _sanitize_node_value(node: Dict, key: str, raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    password = _node_is_password(node)
    editable = _node_is_input(node)
    if password and raw:
        return REDACTED
    if editable and key in _NODE_INPUT_KEYS and raw:
        return REDACTED
    return redact_text(raw)


def _sanitize_node_dict(node: Dict) -> Dict:
    cleaned = {}
    for key, value in node.items():
        if key in _NODE_TEXT_KEYS:
            cleaned[key] = _sanitize_node_value(node, key, value)
        elif key == "password" and _is_bool_flag(value):
            cleaned[key] = value
        elif key in ("children", "nodes") and isinstance(value, list):
            cleaned[key] = [
                _sanitize_node_dict(item) if _looks_like_node(item) else _walk_fields(item, key)
                for item in value
            ]
        else:
            cleaned[key] = _walk_fields(value, key)
    return cleaned


def sanitize_xml(xml: str) -> str:
    """Parse TreeDumper / uiautomator XML and redact sensitive node payloads."""
    if not xml or "<hierarchy" not in xml:
        return redact_text(xml or "")
    start = xml.index("<hierarchy")
    end = xml.rindex(">") + 1
    prefix, suffix = xml[:start], xml[end:]
    root = ET.fromstring(xml[start:end])

    def walk(el: ET.Element) -> None:
        password = (el.get("password") or "").lower() == "true"
        editable = (el.get("editable") or "").lower() == "true" or "EditText" in (el.get("class") or "")
        for attr, raw in list(el.attrib.items()):
            if attr == "password":
                continue
            if attr in _XML_SECRET_ATTRS:
                if password and raw:
                    el.set(attr, REDACTED)
                elif editable and attr == "text" and raw:
                    el.set(attr, REDACTED)
                else:
                    el.set(attr, redact_text(raw))
            else:
                el.set(attr, redact_text(raw))
        for child in list(el):
            walk(child)

    for el, attr, placeholder in _context_leaks([_xml_labels(root)]):
        el.set(attr, placeholder)
    walk(root)
    body = _serialize(root)
    return prefix + body + suffix


def _serialize(el: ET.Element) -> str:
    attrs = "".join(f' {k}="{_xml_escape(v)}"' for k, v in el.attrib.items())
    children = "".join(_serialize(child) for child in list(el))
    if children:
        return f"<{el.tag}{attrs}>{children}</{el.tag}>"
    return f"<{el.tag}{attrs}/>"


def _sensitive_key(name: str) -> bool:
    key = (name or "").strip().lower().replace("-", "_")
    return key in _SENSITIVE_KEYS or key.endswith("_password") or key.endswith("_token")


def _walk_fields(value: Any, key: str = "") -> Any:
    if _sensitive_key(key):
        if value in (None, "", False, True):
            return value
        return REDACTED
    if isinstance(value, str):
        if key == "raw_xml" or "<hierarchy" in value:
            return sanitize_xml(value)
        return redact_text(value)
    if isinstance(value, list):
        if key == "nodes":
            return [
                _sanitize_node_dict(item) if _looks_like_node(item) else _walk_fields(item, key)
                for item in value
            ]
        return [_walk_fields(v, key) for v in value]
    if isinstance(value, dict):
        if _looks_like_node(value):
            return _sanitize_node_dict(value)
        return {k: _walk_fields(v, k) for k, v in value.items()}
    return value


def _walk(value: Any, key: str = "") -> Any:
    # Context first: field-level redaction may remove the label that gives a number its meaning.
    return _walk_fields(_redact_context(value), key)


def review_sanitized(row: Dict) -> List[str]:
    """Independent recheck. Returns leak reasons; empty means the record is clean."""
    issues: List[str] = []

    def walk_xml(xml: str) -> None:
        if not xml or "<hierarchy" not in xml:
            hits = pii_hits(xml)
            if hits:
                issues.append("unsanitized_raw_xml:" + ",".join(hits))
            return
        start = xml.index("<hierarchy")
        end = xml.rindex(">") + 1
        root = ET.fromstring(xml[start:end])
        for _, _, placeholder in _context_leaks([_xml_labels(root)]):
            issues.append("unsanitized_raw_xml:" + placeholder.strip("[]"))

        def walk(el: ET.Element) -> None:
            password = (el.get("password") or "").lower() == "true"
            editable = (el.get("editable") or "").lower() == "true" or "EditText" in (el.get("class") or "")
            for attr in _XML_SECRET_ATTRS:
                raw = el.get(attr) or ""
                if password and raw and raw not in SAFE_INPUT_VALUES:
                    issues.append("unsanitized_password_node")
                if editable and attr == "text" and raw not in SAFE_INPUT_VALUES:
                    issues.append("unsanitized_input_text")
                hits = pii_hits(raw)
                if hits:
                    issues.append("unsanitized_raw_xml:" + ",".join(hits))
            for attr, raw in el.attrib.items():
                if attr == "password":
                    continue
                hits = pii_hits(raw or "")
                if hits:
                    issues.append("unsanitized_raw_xml:" + ",".join(hits))
            for child in list(el):
                walk(child)

        walk(root)

    def walk_node(node: Dict) -> None:
        password = _node_is_password(node)
        editable = _node_is_input(node)
        for key, value in node.items():
            if key in _NODE_TEXT_KEYS and isinstance(value, str):
                if password and value not in SAFE_INPUT_VALUES:
                    issues.append("unsanitized_password_node")
                if editable and key in _NODE_INPUT_KEYS and value not in SAFE_INPUT_VALUES:
                    issues.append("unsanitized_input_text")
                hits = pii_hits(value)
                if hits:
                    issues.append("unsanitized_node:" + ",".join(hits))
            elif key == "password" and _is_bool_flag(value):
                continue
            elif key in ("children", "nodes") and isinstance(value, list):
                for item in value:
                    if _looks_like_node(item):
                        walk_node(item)
                    else:
                        walk_value(item, key)
            else:
                walk_value(value, key)

    def walk_value(value: Any, key: str = "") -> None:
        if _sensitive_key(key):
            if value not in (None, "", False, True, REDACTED) and not (
                isinstance(value, str) and value in SAFE_INPUT_VALUES
            ):
                issues.append("unsanitized_field:" + key)
            return
        if isinstance(value, str):
            if key == "raw_xml" or "<hierarchy" in value:
                walk_xml(value)
                return
            hits = pii_hits(value)
            if hits:
                issues.append(f"unsanitized_{key or 'text'}:" + ",".join(hits))
            return
        if isinstance(value, list):
            for item in value:
                if key == "nodes" and _looks_like_node(item):
                    walk_node(item)
                else:
                    walk_value(item, key)
            return
        if isinstance(value, dict):
            if _looks_like_node(value):
                walk_node(value)
                return
            for child_key, child in value.items():
                walk_value(child, child_key)

    for _, _, placeholder in _context_leaks([_json_labels(row)]):
        issues.append("unsanitized_node:" + placeholder.strip("[]"))
    walk_value(row)
    return issues


def sanitize_record(row: Dict) -> Dict:
    cleaned = _walk(dict(row))
    cleaned["schema_version"] = SCHEMA_VERSION
    issues = review_sanitized(cleaned)
    if issues:
        raise ValueError("sanitize_recheck_failed:" + ",".join(issues))
    cleaned["sanitized"] = True
    assert_record_clean(cleaned)
    return cleaned


# `_TOKENISH` and `_ACCOUNT` miss JSON text, where a quote sits between the key and the colon.
_QUOTED_SECRET = re.compile(
    r"""(?i)["'](?:password|passwd|pwd|token|secret|cookie|authorization|账号|帐号|用户名|昵称|私信)\\?["']\s*[:=]"""
)


def sanitize_log(value: Any, key: str = "") -> Any:
    """Redact a log value so that `review_sanitized` accepts it.

    `redact_text` keeps the prefix of e.g. `账号:[redacted]`, which the review still reports, so any
    string that is not clean after redaction is dropped whole.
    """
    if _sensitive_key(key):
        return value if value is None or value == "" or isinstance(value, bool) else REDACTED
    if isinstance(value, str):
        if "<hierarchy" in value or _QUOTED_SECRET.search(value):
            return REDACTED
        cleaned = redact_text(value)
        return REDACTED if pii_hits(cleaned) else cleaned
    if isinstance(value, dict):
        return {sanitize_log(str(k)): sanitize_log(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_log(v, key) for v in value]
    return value


def safe_log_record(record: Dict) -> Dict:
    """Sanitize a step record and check the result. A record that still fails is withheld."""
    cleaned = sanitize_log(_redact_context(record))
    try:
        issues = review_sanitized(cleaned)
    except Exception as exc:
        issues = [type(exc).__name__]
    if not issues:
        return cleaned
    return {
        **{k: cleaned.get(k) for k in ("run_id", "step") if isinstance(cleaned.get(k), (str, int))},
        # The part after ":" can name a key that came from model output.
        "log_withheld": sorted({issue.split(":")[0] for issue in issues}),
    }


def safe_xml(xml: str) -> Tuple[Optional[str], List[str]]:
    """(sanitized tree, []) or (None, reasons) if it does not pass review."""
    try:
        cleaned = sanitize_xml(xml)
        issues = review_sanitized({"raw_xml": cleaned})
    except Exception as exc:
        return None, [type(exc).__name__]
    return (None, sorted({issue.split(":")[0] for issue in issues})) if issues else (cleaned, [])


def inspect_text(text: str, field: str) -> List[str]:
    return [f"{field}:{hit}" for hit in pii_hits(text)]


def _assert_xml_clean(xml: str) -> None:
    issues = []
    probe = {"raw_xml": xml}
    issues.extend(review_sanitized(probe))
    if issues:
        raise ValueError(issues[0])


def _assert_value_clean(value: Any, key: str = "") -> None:
    issues = review_sanitized({key or "value": value} if key else (value if isinstance(value, dict) else {"value": value}))
    if issues:
        raise ValueError(issues[0])


def assert_record_clean(row: Dict) -> None:
    if row.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("bad_schema_version")
    if row.get("sanitized") is not True:
        raise ValueError("sanitized_flag_required")
    issues = review_sanitized(row)
    if issues:
        raise ValueError(issues[0])
    for field in ("goal", "pkg"):
        if field in row and isinstance(row[field], str) and pii_hits(row[field]):
            raise ValueError(f"unsanitized_{field}:" + ",".join(pii_hits(row[field])))
    for item in row.get("history") or []:
        if pii_hits(str(item)):
            raise ValueError("unsanitized_history")


def load_jsonl(path) -> List[Dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                assert_record_clean(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no} {exc}") from exc
            rows.append(row)
    return rows
