"""Desensitize accessibility trees and JSON records. A sanitized=true flag is not enough."""

import json
import re
from typing import Any, Dict, Iterable, List, Tuple

SCHEMA_VERSION = "b04_real_tree_v1"

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_IDCARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_TOKENISH = re.compile(r"(?i)(password|passwd|token|secret|cookie|authorization)\s*[:=]\s*\S+")
_ACCOUNT = re.compile(r"(账号|帐号|用户名|昵称)[:：]\s*\S+")


def pii_hits(text: str) -> List[str]:
    hits = []
    if _PHONE.search(text or ""):
        hits.append("phone")
    if _EMAIL.search(text or ""):
        hits.append("email")
    if _IDCARD.search(text or ""):
        hits.append("idcard")
    if _TOKENISH.search(text or ""):
        hits.append("credential")
    return hits


def redact_text(text: str) -> str:
    out = text or ""
    out = _PHONE.sub("[phone]", out)
    out = _EMAIL.sub("[email]", out)
    out = _IDCARD.sub("[id]", out)
    out = _TOKENISH.sub(r"\1=[redacted]", out)
    out = _ACCOUNT.sub(r"\1:[redacted]", out)
    return out


def _walk(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [_walk(v) for v in value]
    if isinstance(value, dict):
        return {k: _walk(v) for k, v in value.items()}
    return value


def sanitize_record(row: Dict) -> Dict:
    cleaned = _walk(dict(row))
    cleaned["schema_version"] = SCHEMA_VERSION
    cleaned["sanitized"] = True
    assert_record_clean(cleaned)
    return cleaned


def inspect_text(text: str, field: str) -> List[str]:
    return [f"{field}:{hit}" for hit in pii_hits(text)]


def assert_record_clean(row: Dict) -> None:
    blob = json.dumps(row, ensure_ascii=False)
    hits = pii_hits(blob)
    if hits:
        raise ValueError("unsanitized_pii:" + ",".join(hits))
    if row.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("bad_schema_version")
    if row.get("sanitized") is not True:
        raise ValueError("sanitized_flag_required")
    for field in ("goal", "pkg", "raw_xml"):
        if field in row and isinstance(row[field], str):
            field_hits = pii_hits(row[field])
            if field_hits:
                raise ValueError(f"unsanitized_{field}:" + ",".join(field_hits))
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
