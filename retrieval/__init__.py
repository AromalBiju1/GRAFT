"""Retrieval — walks the tree at the depth the router selects.

Contract: docs/interfaces.md sections 4-5 (Router <-> Retrieval).
Uses :class:`vector_store.ChromaVectorStore` for ANN search then filters by
level to honour the requested depth.

Depth semantics: ``retrieval_depth`` is the *deepest* level to consider, not
the only level. Retrieving at a single exact level silently returns nothing
whenever the requested level is absent from a given document's tree -- a
one-chunk document has only levels 0 and 1, so a depth-2 query found zero
results and answered "No context provided." This module therefore walks from
the leaves up to the requested depth and merges the hits, keeping the deeper
(summarised) nodes ahead of the shallower ones when scores tie.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from config import settings
from embeddings import collection_name as default_collection_name
from retrieval.hybrid_index import (
    HybridIndex,
    clear_hybrid_index_cache,
    get_hybrid_index,
    normalize_query_vec,
)
from vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

#: Hard ceiling on tree depth, matching the 0..2 contract in the router.
MAX_RETRIEVAL_DEPTH = 2

_SPEC_REF_RE = re.compile(r"\b(RFC|SP|IEEE|ISO)\s*[-_:]?\s*(\d+(?:-\d+)?)\b", re.I)
_IDENT_RE = re.compile(
    r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b"
    r"|\b(?:ConvS2S|Transformer|BLEU|HTTP/\d+\.\d+|TLS\s*\d+\.\d+|WMT\s*\d{4})\b"
    r"|\b[A-Z][A-Za-z0-9]*(?:\d+[A-Za-z0-9]*)+[A-Za-z0-9]*\b",
)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "against",
        "agree",
        "also",
        "between",
        "both",
        "compare",
        "comparing",
        "comparison",
        "could",
        "does",
        "doing",
        "during",
        "each",
        "explain",
        "from",
        "have",
        "higher",
        "how",
        "into",
        "many",
        "more",
        "most",
        "other",
        "paper",
        "papers",
        "reported",
        "reconcile",
        "separate",
        "says",
        "say",
        "score",
        "scores",
        "than",
        "that",
        "their",
        "them",
        "these",
        "they",
        "this",
        "those",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
        "your",
    }
)


def _where(
    filters: Mapping[str, Any] | None,
    level: int | None,
    *,
    as_range: bool = False,
) -> dict[str, Any] | None:
    """Build a valid Chroma ``where`` clause for *filters* plus a level.

    Chroma accepts only a single top-level operator in ``where``, so merging
    ``{"document_id": "doc_001"}`` with ``{"level": 1}`` into one flat dict
    raises ``ValueError: Expected where to have exactly one operator``. Multiple
    equality conditions must be combined with ``$and``.

    With ``as_range`` the level becomes ``{"$in": [0 .. level]}``, which lets a
    depth-capped search run as one round trip instead of one query per level.
    """
    conditions: list[dict[str, Any]] = []
    for key, value in (filters or {}).items():
        conditions.append({key: value} if not isinstance(value, Mapping) else {key: dict(value)})
    if level is not None:
        conditions.append({"level": {"$in": list(range(level + 1))} if as_range else level})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def retrieve(
    query_embedding: list[float],
    *,
    n_results: int = 5,
    retrieval_depth: int | None = None,
    filters: dict[str, Any] | None = None,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve nearest nodes at or above *retrieval_depth*.

    Args:
        query_embedding: embedding for the user query. Must match the dimension
            the index was built with; :mod:`embeddings` guarantees this.
        n_results: top-k.
        retrieval_depth: deepest tree level to include. ``None`` searches all
            levels. Values above :data:`MAX_RETRIEVAL_DEPTH` are clamped.
        filters: additional equality filters (e.g. ``{"document_id": ...}``),
            combined with the level filter using Chroma's ``$and``.
        persist_path / collection_name: override defaults from settings.

    Returns:
        Up to *n_results* dicts with keys ``chunk_id``, ``text``, ``distance``,
        ``score`` and ``metadata`` (docs/interfaces.md section 5), ordered by
        descending score.
    """
    if not query_embedding:
        raise ValueError("query_embedding must be a non-empty list of floats")
    if n_results < 1:
        raise ValueError("n_results must be >= 1")

    depth = (
        None if retrieval_depth is None else max(0, min(int(retrieval_depth), MAX_RETRIEVAL_DEPTH))
    )

    # Cached store: opening a Chroma collection costs ~6 ms, which was a
    # meaningful share of a warm query. Never closed here -- it is shared.
    store = ChromaVectorStore.shared(
        persist_path=Path(persist_path) if persist_path else settings.chroma_path,
        collection_name=collection_name or default_collection_name(),
    )
    if depth is None:
        return store.query(
            embedding=query_embedding, n_results=n_results, filters=_where(filters, None)
        )

    # One round trip covering every level the depth allows. Querying each level
    # separately cost depth+1 sequential Chroma calls for the same answer, since
    # the output is score-sorted either way.
    hits = store.query(
        embedding=query_embedding,
        n_results=n_results,
        filters=_where(filters, depth, as_range=True),
    )
    hits = [h for h in hits if int((h.get("metadata") or {}).get("level", -1)) <= depth]
    hits.sort(key=lambda h: float(h.get("score") or 0.0), reverse=True)
    return hits[:n_results]


def pack_hierarchical_context(
    hits: list[dict[str, Any]],
    *,
    complexity: str | None = None,
    max_summaries: int = 2,
    max_chunks: int | None = None,
) -> list[dict[str, Any]]:
    """Order hits for LLM synthesis: summary-first for complex queries, score order otherwise."""
    if not hits:
        return []
    limit = len(hits) if max_chunks is None else max(1, max_chunks)
    if complexity != "complex":
        return hits[:limit]

    summaries: list[dict[str, Any]] = []
    leaves: list[dict[str, Any]] = []
    for hit in hits:
        level = int((hit.get("metadata") or {}).get("level", 0) or 0)
        if level > 0 and len(summaries) < max_summaries:
            summaries.append(hit)
        else:
            leaves.append(hit)

    remaining = max(0, limit - len(summaries))
    return [*summaries, *leaves[:remaining]]


def _extract_query_signals(query_text: str) -> tuple[list[dict[str, str]], list[str], list[str]]:
    """Extract spec references, technical identifiers, and content keywords."""
    spec_refs: list[dict[str, str]] = []
    seen_specs: set[str] = set()
    for match in _SPEC_REF_RE.finditer(query_text):
        prefix = match.group(1).upper()
        num = match.group(2)
        key = f"{prefix}:{num}".lower()
        if key not in seen_specs:
            seen_specs.add(key)
            spec_refs.append(
                {
                    "raw": f"{prefix} {num}",
                    "prefix": prefix.lower(),
                    "num": num,
                    "compact": f"{prefix.lower()}{num}",
                }
            )

    identifiers: list[str] = []
    seen_idents: set[str] = set()
    for match in _IDENT_RE.finditer(query_text):
        tok = match.group(0).strip()
        if not tok or tok.lower() in seen_idents:
            continue
        if any(tok.lower() in {s["raw"].lower(), s["compact"]} for s in spec_refs):
            continue
        seen_idents.add(tok.lower())
        identifiers.append(tok)

    keywords: list[str] = []
    seen_kw: set[str] = set()
    for tok in _WORD_RE.findall(query_text):
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        if (len(low) >= 4 or any(c.isdigit() for c in low)) and low not in seen_kw:
            seen_kw.add(low)
            keywords.append(low)

    return spec_refs, identifiers, keywords


def _score_hybrid(
    hit: dict[str, Any],
    spec_refs: Sequence[Mapping[str, str]],
    identifiers: Sequence[str],
    keywords: Sequence[str],
    doc_map: Mapping[str, set[str]],
) -> float:
    base = float(hit.get("score") or 0.0)
    text_low = str(hit.get("text") or "").lower()
    meta = hit.get("metadata") or {}
    doc_id = str(meta.get("document_id") or "")
    source = str(meta.get("source") or "")
    meta_low = f"{doc_id} {source}".lower()

    bonus = 0.0
    for spec in spec_refs:
        raw_low = spec["raw"].lower()
        compact = spec["compact"]
        num = spec["num"]
        matched_doc_ids = doc_map.get(spec["raw"], set())
        if doc_id in matched_doc_ids or compact in meta_low:
            bonus += 0.14
        elif raw_low in text_low or compact in text_low or f"{spec['prefix']}: {num}" in text_low:
            bonus += 0.08

    for ident in identifiers:
        if ident.lower() in text_low or ident.lower() in meta_low:
            has_code_marker = "_" in ident or any(c.isdigit() for c in ident)
            bonus += 0.10 if has_code_marker else 0.04

    if keywords:
        matched_kw = sum(1 for kw in keywords if kw in text_low)
        bonus += 0.08 * (matched_kw / len(keywords))

    return base + min(bonus, 0.35)


def _merge_candidates(
    candidates: Sequence[dict[str, Any]],
    spec_refs: Sequence[Mapping[str, str]],
    identifiers: Sequence[str],
    keywords: Sequence[str],
    doc_map: Mapping[str, set[str]],
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for hit in candidates:
        cid = str(hit.get("chunk_id") or "")
        if not cid:
            continue
        hybrid_score = _score_hybrid(hit, spec_refs, identifiers, keywords, doc_map)
        scored = dict(hit)
        scored["_hybrid_score"] = hybrid_score
        prev = by_id.get(cid)
        if prev is None or hybrid_score > prev["_hybrid_score"]:
            by_id[cid] = scored
    ranked = sorted(by_id.values(), key=lambda h: float(h["_hybrid_score"]), reverse=True)
    for item in ranked:
        item.pop("_hybrid_score", None)
    return ranked


def _build_hop_queries(
    query_text: str,
    spec_refs: Sequence[Mapping[str, str]],
    identifiers: Sequence[str],
    keywords: Sequence[str],
) -> list[tuple[str, list[dict[str, str]], list[str]]]:
    """Decompose multi-entity / comparison queries into focused sub-queries."""
    topic_words = [
        kw
        for kw in keywords
        if not any(kw in (s["prefix"], s["num"], s["compact"]) for s in spec_refs)
        and not any(kw == ident.lower() for ident in identifiers)
    ]
    topic_tail = " ".join(topic_words[:6])

    if len(spec_refs) >= 2:
        return [
            (f"{spec['raw']} {topic_tail}".strip(), [dict(spec)], list(identifiers))
            for spec in spec_refs[:3]
        ]

    entity_idents = [i for i in identifiers if i.lower() not in {"bleu"}]
    if len(entity_idents) >= 2:
        return [
            (f"{ent} {topic_tail}".strip(), [dict(s) for s in spec_refs], [ent])
            for ent in entity_idents[:3]
        ]

    parts = [
        p.strip()
        for p in re.split(r"\b(?:versus|vs\.?|compared\s+(?:with|to))\b|;", query_text, flags=re.I)
        if len(p.strip().split()) >= 3
    ]
    if len(parts) >= 2:
        return [(p, [dict(s) for s in spec_refs], list(identifiers)) for p in parts[:3]]
    return []


def _expand_summary_leaves_in_memory(
    index: HybridIndex,
    summary_hits: Sequence[dict[str, Any]],
    q_vec: np.ndarray,
    allowed_leaf_set: set[int] | None,
) -> list[dict[str, Any]]:
    """Expand matched summary nodes down ``child_ids`` using pre-normalized *q_vec*."""
    if not summary_hits or not index.leaf_ids:
        return []

    frontier: list[tuple[str, float]] = []
    for hit in summary_hits:
        raw = str((hit.get("metadata") or {}).get("child_ids") or "")
        parent_score = float(hit.get("score") or 0.0)
        for cid in raw.split(","):
            cid_s = cid.strip()
            if cid_s:
                frontier.append((cid_s, parent_score))

    if not frontier:
        return []

    leaf_indices: list[int] = []
    seen_ids: set[str] = set()
    for _ in range(3):
        next_frontier: list[tuple[str, float]] = []
        for cid, parent_score in frontier:
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            leaf_idx = index.id_to_leaf_idx.get(cid)
            if leaf_idx is not None:
                if allowed_leaf_set is None or leaf_idx in allowed_leaf_set:
                    leaf_indices.append(leaf_idx)
                continue
            sum_idx = index.id_to_summary_idx.get(cid)
            if sum_idx is not None:
                raw_children = str(index.summary_metadatas[sum_idx].get("child_ids") or "")
                for child in raw_children.split(","):
                    child_s = child.strip()
                    if child_s and child_s not in seen_ids:
                        next_frontier.append((child_s, parent_score))
        if not next_frontier:
            break
        frontier = next_frontier

    if not leaf_indices:
        return []

    unique_idx = np.asarray(sorted(set(leaf_indices)), dtype=np.int32)
    row_ids, scores = index.score_leaves(
        q_vec,
        candidate_indices=unique_idx,
        use_subwindows=False,
        subwindow_threshold=0.0,
    )
    return index.gather_top_k(row_ids, scores, int(row_ids.size))


def _scoped_filters_for_docs(
    filters: Mapping[str, Any] | None,
    doc_ids: set[str],
) -> dict[str, Any] | None:
    if filters and "document_id" in filters:
        return dict(filters)
    if not doc_ids:
        return dict(filters) if filters else None
    scoped = dict(filters or {})
    scoped["document_id"] = next(iter(doc_ids)) if len(doc_ids) == 1 else {"$in": sorted(doc_ids)}
    return scoped


def _score_candidate_pool(
    index: HybridIndex,
    q_vec: np.ndarray,
    *,
    depth: int,
    n_results: int,
    filters: Mapping[str, Any] | None,
    scoped_filters: Mapping[str, Any] | None,
    lexical_tokens: Sequence[str],
    subwindow_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    cand_idx = index.resolve_leaf_indices(scoped_filters)
    row_ids, dense_scores = index.score_leaves(
        q_vec,
        candidate_indices=cand_idx,
        use_subwindows=False,
        subwindow_threshold=subwindow_threshold,
        top_m_leaves=64,
    )

    # Low-confidence fallback to full corpus only when caller did not pin document_id
    if (
        cand_idx is not None
        and "document_id" not in (filters or {})
        and (dense_scores.size == 0 or float(dense_scores.max()) < 0.35)
    ):
        cand_idx = index.resolve_leaf_indices(filters)
        row_ids, dense_scores = index.score_leaves(
            q_vec,
            candidate_indices=cand_idx,
            use_subwindows=True,
            top_m_leaves=64,
        )

    if lexical_tokens and dense_scores.size > 0:
        bm25 = index.bm25_scores(lexical_tokens, candidate_indices=cand_idx)
        max_bm25 = float(bm25.max()) if bm25.size > 0 else 0.0
        if max_bm25 > 0.0:
            dense_scores = dense_scores + 0.12 * (bm25 / max_bm25)

    pool_size = max(n_results * 4, 20)
    pool = index.gather_top_k(row_ids, dense_scores, pool_size)

    if depth >= 1 and index.summary_ids:
        sum_idx = index.resolve_summary_indices(max_level=depth, filters=scoped_filters)
        sum_rows, sum_scores = index.score_summaries(q_vec, candidate_indices=sum_idx)
        sum_hits = index.gather_top_k(
            sum_rows, sum_scores, max(3, min(n_results, 6)), is_summary=True
        )
        allowed_set = {int(i) for i in cand_idx} if cand_idx is not None else None
        pool.extend(_expand_summary_leaves_in_memory(index, sum_hits[:3], q_vec, allowed_set))

    return pool


def _primary_satisfies_targets(
    ranked_hits: Sequence[Mapping[str, Any]],
    target_docs: set[str],
    *,
    n_results: int,
    min_hits_per_doc: int = 2,
    min_score: float = 0.45,
) -> bool:
    """Return True when top-*n_results* already cover every target doc strongly."""
    if not target_docs or n_results < len(target_docs) * min_hits_per_doc:
        return False
    counts: dict[str, int] = {}
    for hit in ranked_hits[:n_results]:
        did = str((hit.get("metadata") or {}).get("document_id") or "")
        score = float(hit.get("score") or 0.0)
        if did in target_docs and score >= min_score:
            counts[did] = counts.get(did, 0) + 1
    return all(counts.get(did, 0) >= min_hits_per_doc for did in target_docs)


def _batch_embed_hop_queries(
    embedder: Callable[[str], Sequence[float]],
    hop_queries: Sequence[str],
) -> np.ndarray:
    """Embed *hop_queries* in one batch call when supported, returning normalized ``(H, D)``."""
    batch_fn = getattr(embedder, "embed_texts", None)
    if callable(batch_fn):
        raw_vectors = batch_fn(list(hop_queries))
    else:
        raw_vectors = [embedder(q) for q in hop_queries]
    normed = [normalize_query_vec(vec) for vec in raw_vectors]
    return np.ascontiguousarray(np.vstack(normed), dtype=np.float32)


def retrieve_adaptive(
    query_text: str,
    query_embedding: Sequence[float],
    *,
    retrieval_depth: int = 0,
    activated_modules: Sequence[str] = (),
    n_results: int = 5,
    filters: dict[str, Any] | None = None,
    embedder: Callable[[str], Sequence[float]] | None = None,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
    subwindow_threshold: float = 0.45,
    use_reranker: bool | None = None,
    complexity: str | None = None,
    reranker: Any | None = None,
    trace: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Query-aware retrieval backed by a versioned in-memory :class:`HybridIndex`.

    - Normalizes *query_embedding* once per query.
    - Uses ``store_version`` (zero ``collection.count()`` calls on warm hits).
    - Scopes BLAS matmul via O(1) ``doc_to_leaf_indices`` lookups when filters
      or spec references target specific documents, widening only on low confidence.
    - Batches multi-hop re-embedding via ``embedder.embed_texts`` and scores
      shared candidate pools in one BLAS GEMM (``doc_embs @ H.T``).
    - Skips sub-window vectors on confident simple depth-0 queries and refines
      at most the top-64 candidate leaves when below *subwindow_threshold*.
    - Supports optional cascade-gated cross-encoder reranking with trace output.
    """
    if not query_embedding:
        raise ValueError("query_embedding must be a non-empty list of floats")
    if n_results < 1:
        raise ValueError("n_results must be >= 1")

    depth = max(0, min(int(retrieval_depth), MAX_RETRIEVAL_DEPTH))
    store = ChromaVectorStore.shared(
        persist_path=Path(persist_path) if persist_path else settings.chroma_path,
        collection_name=collection_name or default_collection_name(),
    )
    index = get_hybrid_index(store, persist_path=persist_path, collection_name=collection_name)
    if not index.leaf_ids and not index.summary_ids:
        return []

    q_vec = normalize_query_vec(query_embedding)
    spec_refs, identifiers, keywords = _extract_query_signals(query_text)

    # Fast path for simple depth-0 factual queries without technical identifiers.
    if depth == 0 and "multi_hop" not in activated_modules and not spec_refs and not identifiers:
        cand_idx = index.resolve_leaf_indices(filters)
        row_ids, scores = index.score_leaves(
            q_vec,
            candidate_indices=cand_idx,
            use_subwindows=False,
            subwindow_threshold=subwindow_threshold,
            top_m_leaves=64,
        )
        if (
            cand_idx is not None
            and "document_id" not in (filters or {})
            and (scores.size == 0 or float(scores.max()) < 0.35)
        ):
            row_ids, scores = index.score_leaves(
                q_vec,
                candidate_indices=None,
                use_subwindows=True,
                top_m_leaves=64,
            )
        return index.gather_top_k(row_ids, scores, n_results)

    doc_map = index.candidate_doc_ids_for_specs(spec_refs, filters)
    target_docs = {did for docs in doc_map.values() for did in docs}
    scoped_filters = _scoped_filters_for_docs(filters, target_docs)

    lexical_tokens: list[str] = [spec["num"] for spec in spec_refs if spec["raw"] not in doc_map]
    for ident in identifiers:
        if ident not in lexical_tokens:
            lexical_tokens.append(ident)
    for kw in keywords[:4]:
        if kw not in lexical_tokens:
            lexical_tokens.append(kw)

    pool = _score_candidate_pool(
        index,
        q_vec,
        depth=depth,
        n_results=n_results,
        filters=filters,
        scoped_filters=scoped_filters,
        lexical_tokens=lexical_tokens,
        subwindow_threshold=subwindow_threshold,
    )
    global_ranked = _merge_candidates(pool, spec_refs, identifiers, keywords, doc_map)

    rerank_active = (
        bool(getattr(settings, "enable_reranker", False))
        if use_reranker is None
        else bool(use_reranker)
    )
    is_multi_hop = "multi_hop" in activated_modules or depth >= 2
    resolved_complexity = complexity or ("complex" if is_multi_hop else "moderate")

    def _finalize(ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rerank_active:
            return ranked[:n_results]
        from retrieval.reranker import rerank_candidates

        return rerank_candidates(
            query_text,
            ranked,
            top_k=n_results,
            targets=sorted(target_docs),
            apply_diversity=is_multi_hop or len(target_docs) >= 2,
            complexity=resolved_complexity,
            reranker=reranker,
            trace=trace,
        )

    hops = _build_hop_queries(query_text, spec_refs, identifiers, keywords) if is_multi_hop else []
    if not hops or embedder is None:
        return _finalize(global_ranked)

    if _primary_satisfies_targets(global_ranked, target_docs, n_results=n_results):
        if trace is not None:
            trace["multi_hop_skipped"] = True
        return _finalize(global_ranked)

    hop_queries = [h[0] for h in hops]
    hop_matrix = _batch_embed_hop_queries(embedder, hop_queries)
    if trace is not None:
        trace["multi_hop_skipped"] = False
        trace["multi_hop_queries_batched"] = len(hop_queries)

    # Group hops that share the exact same candidate row slice to execute one GEMM per slice.
    hop_cand_arrays: list[np.ndarray | None] = []
    hop_scoped_filters: list[dict[str, Any] | None] = []
    hop_lex_lists: list[list[str]] = []
    slice_groups: dict[tuple[int, ...] | None, list[int]] = {}
    for hop_idx, (_hop_q, hop_specs, hop_idents) in enumerate(hops):
        hop_docs = {did for spec in hop_specs for did in doc_map.get(spec["raw"], set())}
        h_filters = _scoped_filters_for_docs(filters, hop_docs)
        hop_scoped_filters.append(h_filters)
        hop_lex_lists.append(
            [s["num"] for s in hop_specs if s["raw"] not in doc_map] + [i for i in hop_idents if i]
        )
        cand_idx = index.resolve_leaf_indices(h_filters)
        hop_cand_arrays.append(cand_idx)
        key = None if cand_idx is None else tuple(int(i) for i in cand_idx)
        slice_groups.setdefault(key, []).append(hop_idx)

    batched_scores: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for group_indices in slice_groups.values():
        cand_idx = hop_cand_arrays[group_indices[0]]
        sub_q = hop_matrix[group_indices]
        row_ids, mat_scores = index.score_leaves_batch(sub_q, candidate_indices=cand_idx)
        for local_i, hop_idx in enumerate(group_indices):
            batched_scores[hop_idx] = (row_ids, mat_scores[local_i])

    hop_lists: list[list[dict[str, Any]]] = []
    for hop_idx, (_hop_q, hop_specs, hop_idents) in enumerate(hops):
        hop_q_vec = hop_matrix[hop_idx]
        cand_idx = hop_cand_arrays[hop_idx]
        h_filters = hop_scoped_filters[hop_idx]
        h_lex = hop_lex_lists[hop_idx]
        row_ids, dense_scores = batched_scores[hop_idx]
        dense_scores = dense_scores.copy()

        # Low-confidence fallback to full corpus only when caller did not pin document_id.
        if (
            cand_idx is not None
            and "document_id" not in (filters or {})
            and (dense_scores.size == 0 or float(dense_scores.max()) < 0.35)
        ):
            cand_idx = index.resolve_leaf_indices(filters)
            row_ids, dense_scores = index.score_leaves(
                hop_q_vec,
                candidate_indices=cand_idx,
                use_subwindows=True,
                top_m_leaves=64,
            )

        if h_lex and dense_scores.size > 0:
            bm25 = index.bm25_scores(h_lex, candidate_indices=cand_idx)
            max_bm25 = float(bm25.max()) if bm25.size > 0 else 0.0
            if max_bm25 > 0.0:
                dense_scores = dense_scores + 0.12 * (bm25 / max_bm25)

        hop_pool = index.gather_top_k(row_ids, dense_scores, max(n_results * 4, 20))
        if depth >= 1 and index.summary_ids:
            sum_idx = index.resolve_summary_indices(max_level=depth, filters=h_filters)
            sum_rows, sum_scores = index.score_summaries(hop_q_vec, candidate_indices=sum_idx)
            sum_hits = index.gather_top_k(
                sum_rows, sum_scores, max(3, min(n_results, 6)), is_summary=True
            )
            allowed_set = {int(i) for i in cand_idx} if cand_idx is not None else None
            hop_pool.extend(
                _expand_summary_leaves_in_memory(index, sum_hits[:3], hop_q_vec, allowed_set)
            )
        hop_lists.append(_merge_candidates(hop_pool, hop_specs, hop_idents, keywords, doc_map))

    # Interleave top hits round-robin (preferring distinct documents on pass 1).
    limit = n_results if not rerank_active else max(n_results * 3, 16)
    interleaved: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()
    seen_docs_first_pass: set[str] = set()
    for hop_list in hop_lists:
        picked: tuple[str, str, dict[str, Any]] | None = None
        for item in hop_list:
            cid = str(item.get("chunk_id") or "")
            did = str((item.get("metadata") or {}).get("document_id") or "")
            if cid and cid not in seen_chunks and (not did or did not in seen_docs_first_pass):
                picked = (cid, did, item)
                break
        if picked is None:
            for item in hop_list:
                cid = str(item.get("chunk_id") or "")
                did = str((item.get("metadata") or {}).get("document_id") or "")
                if cid and cid not in seen_chunks:
                    picked = (cid, did, item)
                    break
        if picked is not None:
            cid, did, item = picked
            seen_chunks.add(cid)
            if did:
                seen_docs_first_pass.add(did)
            interleaved.append(item)
            if len(interleaved) >= limit:
                return _finalize(interleaved)

    max_len = max((len(h) for h in hop_lists), default=0)
    for rank_idx in range(max_len):
        for hop_list in hop_lists:
            if rank_idx >= len(hop_list):
                continue
            item = hop_list[rank_idx]
            cid = str(item.get("chunk_id") or "")
            if cid and cid not in seen_chunks:
                seen_chunks.add(cid)
                interleaved.append(item)
                if len(interleaved) >= limit:
                    return _finalize(interleaved)

    for item in global_ranked:
        cid = str(item.get("chunk_id") or "")
        if cid and cid not in seen_chunks:
            seen_chunks.add(cid)
            interleaved.append(item)
            if len(interleaved) >= limit:
                break
    return _finalize(interleaved)


__all__ = [
    "MAX_RETRIEVAL_DEPTH",
    "HybridIndex",
    "clear_hybrid_index_cache",
    "get_hybrid_index",
    "pack_hierarchical_context",
    "retrieve",
    "retrieve_adaptive",
]
