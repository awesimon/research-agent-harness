from __future__ import annotations

import hashlib
import re


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def content_hash(*parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest


def evidence_id(source_type: str, object_id: str, text: str) -> str:
    return f"ev_{content_hash(source_type, object_id, text)[:20]}"


def compact_summary(text: str, limit: int = 360) -> str:
    value = clean_text(text)
    if len(value) <= limit:
        return value
    truncated = value[:limit].rsplit(" ", 1)[0]
    return f"{truncated}…"

