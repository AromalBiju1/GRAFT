"""Token-based, paragraph-aware document chunking."""

from __future__ import annotations

import bisect
import hashlib
import re
from collections.abc import Callable
from functools import lru_cache

import tiktoken

from indexing.parser import DocumentParsingError


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count ordinary text, including literal special-token strings."""
    return len(_encoding().encode(text, disallowed_special=()))


def _build_span_counter(text: str) -> Callable[[int, int], int]:
    """Encode *text* once and return an O(log N) span token counter."""
    encoding = _encoding()
    tokens = encoding.encode(text, disallowed_special=())
    _, offsets = encoding.decode_with_offsets(tokens)
    total = len(offsets)

    def span_tokens(start: int, end: int) -> int:
        if end <= start:
            return 0
        s_i = start
        while s_i < end and text[s_i].isspace():
            s_i += 1
        if s_i >= end:
            return 0
        e_i = end
        while e_i > s_i and text[e_i - 1].isspace():
            e_i -= 1
        lo = bisect.bisect_left(offsets, s_i)
        if lo > 0 and offsets[lo - 1] < s_i and text[offsets[lo - 1] : s_i].isspace():
            lo -= 1
        hi = bisect.bisect_left(offsets, e_i)
        return max(0, min(total, hi) - lo)

    return span_tokens


def _boundaries(text: str) -> tuple[list[int], set[int]]:
    """Return sentence ends and preferred paragraph ends as source offsets."""
    paragraphs = {match.end() for match in re.finditer(r"\n\s*\n\s*", text)}
    sentences = {match.end() for match in re.finditer(r"""[.!?]["'\u201d\u2019)]*\s+""", text)}
    return sorted(sentences | paragraphs | {len(text)}), paragraphs | {len(text)}


def chunk_text(
    text: str,
    *,
    chunk_size: int = 400,
    overlap: int = 50,
    document_id: str = "doc_001",
    source: str | None = None,
) -> list[dict]:
    """Return standard chunks, preserving source text and sentence boundaries.

    Sizes are cl100k_base tokens. Whole-sentence overlap approximates the
    requested size; it may shrink to allow new content. A sentence larger than
    chunk_size is emitted intact (the target is soft), ensuring progress without
    corrupting Unicode or losing text. ``source`` remains accepted for existing
    callers but is not part of the ingestion chunk schema.
    """
    if not isinstance(text, str) or not text.strip():
        raise DocumentParsingError("text must be a non-empty string")
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be >=1 and 0 <= overlap < chunk_size")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")

    text = text.strip()
    ends, paragraph_ends = _boundaries(text)
    if not ends:
        return []
    span_tokens = _build_span_counter(text)
    chunks: list[dict] = []
    start = 0
    next_unit = 0
    while next_unit < len(ends):
        fitting: list[int] = []
        for unit in range(next_unit, len(ends)):
            if span_tokens(start, ends[unit]) > chunk_size:
                break
            fitting.append(unit)
        if fitting:
            preferred = [unit for unit in fitting if ends[unit] in paragraph_ends]
            last = preferred[-1] if preferred else fitting[-1]
            end = ends[last]
            value = text[start:end].strip()
            tok_count = count_tokens(value)
            # Reconcile rare 1-token BPE leading-whitespace splits without shrinking below 1 unit.
            while len(fitting) > 1 and tok_count > chunk_size:
                fitting = [u for u in fitting if u < last]
                if not fitting:
                    break
                preferred = [unit for unit in fitting if ends[unit] in paragraph_ends]
                last = preferred[-1] if preferred else fitting[-1]
                end = ends[last]
                value = text[start:end].strip()
                tok_count = count_tokens(value)
        else:
            # Drop overlap before emitting an oversized sentence intact.
            start = ends[next_unit - 1] if next_unit else 0
            last = next_unit
            end = ends[last]
            value = text[start:end].strip()
            tok_count = count_tokens(value)

        index = len(chunks)
        chunks.append(
            {
                "chunk_id": hashlib.sha256(f"{document_id}:{index}".encode()).hexdigest(),
                "document_id": document_id,
                "text": value,
                "chunk_index": index,
                "token_count": tok_count,
            }
        )
        next_unit = last + 1
        if next_unit == len(ends):
            break

        # Reuse only a suffix, always consuming at least one new sentence next.
        candidates = [end]
        if overlap:
            for unit in range(last - 1, -1, -1):
                boundary = ends[unit]
                if boundary <= start:
                    break
                suffix_size = span_tokens(boundary, end)
                if span_tokens(boundary, ends[next_unit]) <= chunk_size:
                    candidates.append(boundary)
                if suffix_size >= overlap:
                    break
        start = min(
            candidates,
            key=lambda pos: abs(span_tokens(pos, end) - overlap),
        )
    return chunks


__all__ = ["chunk_text", "count_tokens"]
