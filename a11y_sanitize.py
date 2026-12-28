"""Desensitize accessibility trees and JSON records. A sanitized=true flag is not enough."""

import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List
from xml.sax.saxutils import escape

SCHEMA_VERSION = "b04_real_tree_v1"
REDACTED = "[redacted]"

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IDCARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_TOKENISH = re.compile(
    r"(?i)(?<![\w-])(password|passwd|token|secret|cookie|authorization)\s*[:=]\s*(?!\"?(?:true|false)\b)\S+"
)
_ACCOUNT = re.compile(r"(账号|帐号|用户名|昵称)[:：]\s*\S+")
_PRIVATE = re.compile(r"(私信|私人消息|聊天内容)[:：]?\s*\S+")

_SENSITIVE_KEYS = frozenset({
    "password", "passwd", "pwd", "token", "secret", "cookie", "authorization",
    "credential", "credentials", "account", "username", "user_name", "nickname",
    "phone", "mobile", "tel", "private_message", "private_messages", "dm",
    "dm_content", "chat", "chat_content", "message_content", "input_content",
    "typed_text",
})
_XML_SECRET_ATTRS = ("text", "content-desc", "hint")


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


def redact_text(text: str) -> str:
    out = text or ""
    out = _PHONE.sub("[phone]", out)
    out = _EMAIL.sub("[email]", out)
    out = _IDCARD.sub("[id]", out)
    out = _TOKENISH.sub(r"\1=[redacted]", out)
    out = _ACCOUNT.sub(r"\1:[redacted]", out)
    out = _PRIVATE.sub(r"\1:[redacted]", out)
    return out


def _xml_escape(value: str) -> str:
    return escape(value, {'"': "&quot;"})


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
        for attr in _XML_SECRET_ATTRS:
            raw = el.get(attr)
            if raw is None:
                continue
            if password and raw:
                el.set(attr, REDACTED)
            elif editable and attr == "text" and raw and pii_hits(raw):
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
        return [_walk(v, key) for v in value]
    if isinstance(value, dict):
        return {k: _walk(v, k) for k, v in value.items()}
    return value


def sanitize_record(row: Dict) -> Dict:
    cleaned = _walk(dict(row))
    cleaned["schema_version"] = SCHEMA_VERSION
    cleaned["sanitized"] = True
    assert_record_clean(cleaned)
    return cleaned


def inspect_text(text: str, field: str) -> List[str]:
    return [f"{field}:{hit}" for hit in pii_hits(text)]


def _assert_xml_clean(xml: str) -> None:
    if not xml or "<hierarchy" not in xml:
        hits = pii_hits(xml)
        if hits:
            raise ValueError("unsanitized_raw_xml:" + ",".join(hits))
        return
    start = xml.index("<hierarchy")
    end = xml.rindex(">") + 1
    root = ET.fromstring(xml[start:end])

    def walk(el: ET.Element) -> None:
        password = (el.get("password") or "").lower() == "true"
        for attr in _XML_SECRET_ATTRS:
            raw = el.get(attr) or ""
            if password and raw and raw != REDACTED:
                raise ValueError("unsanitized_password_node")
            hits = pii_hits(raw)
            if hits:
                raise ValueError("unsanitized_raw_xml:" + ",".join(hits))
        # Attribute values other than boolean password flags.
        for attr, raw in el.attrib.items():
            if attr == "password":
                continue
            hits = pii_hits(raw or "")
            if hits:
                raise ValueError("unsanitized_raw_xml:" + ",".join(hits))
        for child in list(el):
            walk(child)

    walk(root)


def _assert_value_clean(value: Any, key: str = "") -> None:
    if _sensitive_key(key):
        if value not in (None, "", False, True, REDACTED) and not (
            isinstance(value, str) and value in ("[phone]", "[email]", "[id]", REDACTED)
        ):
            raise ValueError("unsanitized_field:" + key)
        return
    if isinstance(value, str):
        if key == "raw_xml" or "<hierarchy" in value:
            _assert_xml_clean(value)
            return
        hits = pii_hits(value)
        if hits:
            raise ValueError(f"unsanitized_{key or 'text'}:" + ",".join(hits))
        return
    if isinstance(value, list):
        for item in value:
            _assert_value_clean(item, key)
        return
    if isinstance(value, dict):
        for child_key, child in value.items():
            _assert_value_clean(child, child_key)


def assert_record_clean(row: Dict) -> None:
    if row.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("bad_schema_version")
    if row.get("sanitized") is not True:
        raise ValueError("sanitized_flag_required")
    _assert_value_clean(row)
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
