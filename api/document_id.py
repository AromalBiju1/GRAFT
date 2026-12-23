"""Shared document ID sanitisation and deduplication helpers for /index."""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path

from indexing.config import MAX_DOCUMENT_ID_LENGTH

DOCUMENT_ID_FALLBACK = "doc_001"


def _sanitize_document_id(raw_id: str) -> str:
    """Derive a safe ``document_id`` from a filename or caller-supplied ID."""
    normalized = raw_id.replace("\\", "/")
    stem = Path(normalized).stem or DOCUMENT_ID_FALLBACK
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", stem).strip("_")
    return (sanitized or DOCUMENT_ID_FALLBACK)[:MAX_DOCUMENT_ID_LENGTH]


def _unique_document_id(candidate: str, taken: Collection[str]) -> str:
    """Return *candidate* or a ``_1``/``_2`` suffixed variant not in *taken*."""
    if candidate not in taken:
        return candidate
    suffix = 1
    while f"{candidate}_{suffix}" in taken:
        suffix += 1
    return f"{candidate}_{suffix}"


__all__ = [
    "DOCUMENT_ID_FALLBACK",
    "_sanitize_document_id",
    "_unique_document_id",
]
