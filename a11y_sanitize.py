"""Desensitize accessibility trees and JSON records. A sanitized=true flag is not enough."""

import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
from xml.sax.saxutils import escape

SCHEMA_VERSION = "b04_real_tree_v1"
REDACTED = "[redacted]"
SAFE_INPUT_VALUES = frozenset({"", REDACTED, "[phone]", "[email]", "[id]", "[input]"})

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IDCARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_SAFE_VAL = (
    r"""(?:\\?["']?(?:true|false|null|\[redacted\]|\[phone\]|\[email\]|\[id\]|\[input\])\\?["']?"""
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
    return out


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
                _sanitize_node_dict(item) if _looks_like_node(item) else _walk(item, key)
                for item in value
            ]
        else:
            cleaned[key] = _walk(value, key)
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


def _walk(value: Any, key: str = "") -> Any:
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
                _sanitize_node_dict(item) if _looks_like_node(item) else _walk(item, key)
                for item in value
            ]
        return [_walk(v, key) for v in value]
    if isinstance(value, dict):
        if _looks_like_node(value):
            return _sanitize_node_dict(value)
        return {k: _walk(v, k) for k, v in value.items()}
    return value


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
    cleaned = sanitize_log(record)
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
