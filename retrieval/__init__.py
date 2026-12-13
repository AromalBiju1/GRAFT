"""Retrieval — walks the tree at the depth the router selects.

Contract: docs/interfaces.md sections 4-5 (Router <-> Retrieval).
Uses :class:`vector_store.ChromaVectorStore` for ANN search, expands matched
summary branches down to leaf evidence, and provides query-aware hybrid and
multi-hop retrieval for GRAFT's adaptive pipeline.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from config import settings
from embeddings import collection_name as default_collection_name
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


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _matches_filters(metadata: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    for key, cond in (filters or {}).items():
        val = metadata.get(key)
        if isinstance(cond, Mapping):
            if "$in" in cond and val not in cond["$in"]:
                return False
        elif val != cond:
            return False
    return True


def _where(
    filters: Mapping[str, Any] | None,
    level: int | list[int] | None,
    *,
    as_range: bool = False,
) -> dict[str, Any] | None:
    """Build a valid Chroma ``where`` clause for *filters* plus a level."""
    conditions: list[dict[str, Any]] = []
    for key, value in (filters or {}).items():
        conditions.append({key: value} if not isinstance(value, Mapping) else {key: dict(value)})
    if isinstance(level, list):
        conditions.append({"level": level[0] if len(level) == 1 else {"$in": level}})
    elif level is not None:
        conditions.append({"level": {"$in": list(range(level + 1))} if as_range else level})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _safe_store_query(
    store: ChromaVectorStore,
    embedding: Sequence[float],
    n_results: int,
    filters: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    try:
        return store.query(embedding=embedding, n_results=n_results, filters=filters)
    except Exception:
        return []


def _expand_summary_leaves(
    store: ChromaVectorStore,
    summary_hits: list[dict[str, Any]],
    query_embedding: Sequence[float],
    *,
    filters: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Walk down ``child_ids`` from matched summaries to retrieve Level-0 leaf descendants."""
    collection = getattr(store, "_collection", None)
    if collection is None or not summary_hits:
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

    leaves: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    # Walk at most 3 tree levels (root -> summary -> leaf).
    for _ in range(3):
        batch_ids = [cid for cid, _ in frontier if cid not in seen_ids]
        if not batch_ids:
            break
        seen_ids.update(batch_ids)
        score_hint = dict(frontier)
        frontier = []
        with suppress(Exception):
            res = collection.get(
                ids=batch_ids[:64],
                include=["documents", "metadatas", "embeddings"],
            )
            ids = res.get("ids") or []
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            embs = res.get("embeddings")
            for idx, cid in enumerate(ids):
                meta = (metas[idx] if idx < len(metas) else None) or {}
                doc = docs[idx] if idx < len(docs) else ""
                lvl = int(meta.get("level", 0))
                if lvl == 0:
                    if not _matches_filters(meta, filters):
                        continue
                    emb = embs[idx] if embs is not None and idx < len(embs) else None
                    if emb is not None and len(emb) == len(query_embedding):
                        sim = _cosine_similarity(query_embedding, emb)
                    else:
                        sim = score_hint.get(cid, 0.0) * 0.95
                    leaves[cid] = {
                        "chunk_id": cid,
                        "text": doc,
                        "distance": 1.0 - sim,
                        "score": sim,
                        "metadata": meta,
                    }
                else:
                    raw_children = str(meta.get("child_ids") or "")
                    parent_s = score_hint.get(cid, 0.0)
                    for child in raw_children.split(","):
                        c_s = child.strip()
                        if c_s and c_s not in seen_ids:
                            frontier.append((c_s, parent_s))
    return list(leaves.values())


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

    When ``retrieval_depth >= 1``, GRAFT queries both Level-0 leaves and
    higher-level summaries, expands matching summary branches down to their
    child leaves, and preserves Level-0 evidence slots so summaries guide
    retrieval without crowding out granular evidence.
    """
    if not query_embedding:
        raise ValueError("query_embedding must be a non-empty list of floats")
    if n_results < 1:
        raise ValueError("n_results must be >= 1")

    depth = (
        None if retrieval_depth is None else max(0, min(int(retrieval_depth), MAX_RETRIEVAL_DEPTH))
    )

    store = ChromaVectorStore.shared(
        persist_path=Path(persist_path) if persist_path else settings.chroma_path,
        collection_name=collection_name or default_collection_name(),
    )
    if depth is None:
        return store.query(
            embedding=query_embedding, n_results=n_results, filters=_where(filters, None)
        )

    if depth == 0:
        hits = store.query(
            embedding=query_embedding, n_results=n_results, filters=_where(filters, 0)
        )
        hits = [h for h in hits if int((h.get("metadata") or {}).get("level", -1)) == 0]
        hits.sort(key=lambda h: float(h.get("score") or 0.0), reverse=True)
        return hits[:n_results]

    leaf_hits = _safe_store_query(store, query_embedding, n_results, _where(filters, 0))
    summary_levels = list(range(1, depth + 1))
    summary_hits = _safe_store_query(
        store,
        query_embedding,
        max(3, min(n_results, 6)),
        _where(filters, summary_levels),
    )

    # Expand matched summary nodes top-down to their leaf children.
    expanded_leaves = _expand_summary_leaves(
        store, summary_hits[:3], query_embedding, filters=filters
    )

    by_id: dict[str, dict[str, Any]] = {}
    for hit in [*leaf_hits, *expanded_leaves]:
        cid = str(hit.get("chunk_id") or "")
        if not cid:
            continue
        lvl = int((hit.get("metadata") or {}).get("level", 0))
        if lvl > depth:
            continue
        prev = by_id.get(cid)
        if prev is None or float(hit.get("score") or 0.0) > float(prev.get("score") or 0.0):
            by_id[cid] = hit

    # Keep all direct leaf hits when n_results is large (preserves subset monotonicity);
    # for focused small-k results (<=10), allow tree-discovered leaves to outrank weaker leaves.
    if n_results > 10 and len(leaf_hits) >= n_results:
        merged = sorted(leaf_hits, key=lambda h: float(h.get("score") or 0.0), reverse=True)
        return merged[:n_results]

    merged = sorted(by_id.values(), key=lambda h: float(h.get("score") or 0.0), reverse=True)
    if len(merged) < n_results:
        for hit in summary_hits:
            cid = str(hit.get("chunk_id") or "")
            if (
                cid
                and cid not in by_id
                and int((hit.get("metadata") or {}).get("level", 0)) <= depth
            ):
                merged.append(hit)
                by_id[cid] = hit
                if len(merged) >= n_results:
                    break
    return merged[:n_results]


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
        if tok and tok.lower() not in seen_idents:
            # Skip already-captured bare spec refs like RFC 793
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


def _document_id_candidates_for_spec(
    store: ChromaVectorStore,
    spec_refs: list[dict[str, str]],
    filters: Mapping[str, Any] | None,
) -> dict[str, set[str]]:
    """Use root/summary metadata to map spec references (e.g. RFC 793) to document_ids."""
    collection = getattr(store, "_collection", None)
    if collection is None or not spec_refs:
        return {}

    try:
        res = collection.get(where={"level": {"$gte": 1}}, include=["metadatas"])
    except Exception:
        return {}

    all_doc_ids = {
        str(m.get("document_id"))
        for m in (res.get("metadatas") or [])
        if m and m.get("document_id") and _matches_filters(m, filters)
    }
    matched: dict[str, set[str]] = {}
    for spec in spec_refs:
        compact = spec["compact"]
        num = spec["num"]
        hits: set[str] = set()
        for doc_id in all_doc_ids:
            low_id = doc_id.lower()
            if compact in low_id or (spec["prefix"] == "sp" and num.replace("-", "_") in low_id):
                hits.add(doc_id)
        if hits:
            matched[spec["raw"]] = hits
    return matched


def _lexical_candidates(
    store: ChromaVectorStore,
    query_embedding: list[float],
    tokens: list[str],
    filters: Mapping[str, Any] | None,
    *,
    per_token: int = 5,
) -> list[dict[str, Any]]:
    """Query Level-0 leaves containing exact technical tokens via Chroma where_document."""
    collection = getattr(store, "_collection", None)
    if collection is None or not tokens:
        return []

    out: list[dict[str, Any]] = []
    base_where = _where(filters, 0)
    for token in tokens[:3]:
        with suppress(Exception):
            q_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": per_token,
                "where_document": {"$contains": token},
                "include": ["documents", "metadatas", "distances"],
            }
            if base_where:
                q_kwargs["where"] = base_where
            resp = collection.query(**q_kwargs)
            ids = (resp.get("ids") or [[]])[0]
            docs = (resp.get("documents") or [[]])[0]
            metas = (resp.get("metadatas") or [[]])[0]
            dists = (resp.get("distances") or [[]])[0]
            for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
                d = float(dist)
                out.append(
                    {
                        "chunk_id": cid,
                        "text": doc,
                        "distance": d,
                        "score": 1.0 - d,
                        "metadata": meta or {},
                    }
                )
    return out


def _score_hybrid(
    hit: dict[str, Any],
    spec_refs: list[dict[str, str]],
    identifiers: list[str],
    keywords: list[str],
    doc_map: dict[str, set[str]],
) -> float:
    base = float(hit.get("score") or 0.0)
    text = str(hit.get("text") or "")
    text_low = text.lower()
    meta = hit.get("metadata") or {}
    doc_id = str(meta.get("document_id") or "")
    source = str(meta.get("source") or "")
    meta_low = f"{doc_id} {source}".lower()

    bonus = 0.0
    # Spec matching (e.g. RFC 793 in text or authoritative document_id)
    for spec in spec_refs:
        raw_low = spec["raw"].lower()
        compact = spec["compact"]
        num = spec["num"]
        matched_doc_ids = doc_map.get(spec["raw"], set())
        if doc_id in matched_doc_ids or compact in meta_low:
            bonus += 0.14
        elif raw_low in text_low or compact in text_low or f"{spec['prefix']}: {num}" in text_low:
            bonus += 0.08

    # High-value technical identifiers (cipher suites, protocol tokens, paper names).
    # Keep acronym boost modest when it lacks digits/underscores so full-title chunks
    # (e.g. "Convolutional Sequence to Sequence Learning") aren't outscored by citations.
    for ident in identifiers:
        if ident.lower() in text_low or ident.lower() in meta_low:
            has_code_marker = "_" in ident or any(c.isdigit() for c in ident)
            bonus += 0.10 if has_code_marker else 0.04

    # General lexical keyword coverage
    if keywords:
        matched_kw = sum(1 for kw in keywords if kw in text_low)
        bonus += 0.08 * (matched_kw / len(keywords))

    return base + min(bonus, 0.35)


def _merge_candidates(
    candidates: list[dict[str, Any]],
    spec_refs: list[dict[str, str]],
    identifiers: list[str],
    keywords: list[str],
    doc_map: dict[str, set[str]],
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
    ranked = sorted(by_id.values(), key=lambda h: h["_hybrid_score"], reverse=True)
    for item in ranked:
        item.pop("_hybrid_score", None)
    return ranked


def _build_hop_queries(
    query_text: str,
    spec_refs: list[dict[str, str]],
    identifiers: list[str],
    keywords: list[str],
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
            (f"{spec['raw']} {topic_tail}".strip(), [spec], identifiers) for spec in spec_refs[:3]
        ]

    # Check distinctive named entities (e.g. ConvS2S + Transformer)
    entity_idents = [i for i in identifiers if i.lower() not in {"bleu"}]
    if len(entity_idents) >= 2:
        return [(f"{ent} {topic_tail}".strip(), spec_refs, [ent]) for ent in entity_idents[:3]]

    # Fallback: clause-based split on comparison markers
    parts = [
        p.strip()
        for p in re.split(r"\b(?:versus|vs\.?|compared\s+(?:with|to))\b|;", query_text, flags=re.I)
        if len(p.strip().split()) >= 3
    ]
    if len(parts) >= 2:
        return [(p, spec_refs, identifiers) for p in parts[:3]]
    return []


def retrieve_adaptive(
    query_text: str,
    query_embedding: list[float],
    *,
    retrieval_depth: int = 0,
    activated_modules: Sequence[str] = (),
    n_results: int = 5,
    filters: dict[str, Any] | None = None,
    embedder: Callable[[str], list[float]] | None = None,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Query-aware retrieval uniting GRAFT's tree walk, identifier scoping, and multi-hop.

    - ``simple`` / depth-0 queries stay fast with leaf-level search unless explicit
      technical identifiers (e.g. ``RFC 793``, ``TLS_RSA_...``) require lexical disambiguation.
    - ``moderate`` / ``complex`` queries expand tree summary branches down to leaves and
      re-rank candidates with hybrid dense + lexical coverage scoring.
    - ``multi_hop`` queries decompose cross-document / multi-entity targets into parallel
      sub-queries and interleave their evidence round-robin so one document cannot crowd out
      another in top-k.
    """
    if not query_embedding:
        raise ValueError("query_embedding must be a non-empty list of floats")
    if n_results < 1:
        raise ValueError("n_results must be >= 1")

    store = ChromaVectorStore.shared(
        persist_path=Path(persist_path) if persist_path else settings.chroma_path,
        collection_name=collection_name or default_collection_name(),
    )
    spec_refs, identifiers, keywords = _extract_query_signals(query_text)

    # Fast path for simple factual queries without technical identifiers.
    if (
        retrieval_depth == 0
        and "multi_hop" not in activated_modules
        and not spec_refs
        and not identifiers
    ):
        return retrieve(
            query_embedding,
            n_results=n_results,
            retrieval_depth=0,
            filters=filters,
            persist_path=persist_path,
            collection_name=collection_name,
        )

    doc_map = _document_id_candidates_for_spec(store, spec_refs, filters)

    # 1. Global candidate pool (tree-expanded leaves + scoped doc hits + lexical hits)
    pool_size = max(n_results * 4, 20)
    pool = retrieve(
        query_embedding,
        n_results=pool_size,
        retrieval_depth=retrieval_depth,
        filters=filters,
        persist_path=persist_path,
        collection_name=collection_name,
    )

    for doc_ids in doc_map.values():
        doc_filter = dict(filters or {})
        if "document_id" not in doc_filter:
            doc_filter["document_id"] = (
                next(iter(doc_ids)) if len(doc_ids) == 1 else {"$in": sorted(doc_ids)}
            )
            pool.extend(
                _safe_store_query(store, query_embedding, max(n_results, 6), _where(doc_filter, 0))
            )

    lexical_tokens: list[str] = []
    for spec in spec_refs:
        if spec["raw"] not in doc_map:
            lexical_tokens.append(spec["num"])
    for ident in identifiers:
        if ident not in lexical_tokens:
            lexical_tokens.append(ident)
    if lexical_tokens:
        pool.extend(_lexical_candidates(store, query_embedding, lexical_tokens, filters))

    global_ranked = _merge_candidates(pool, spec_refs, identifiers, keywords, doc_map)

    # 2. Multi-hop sub-query decomposition + round-robin diversity interleaving
    is_multi_hop = "multi_hop" in activated_modules or retrieval_depth >= 2
    hops = _build_hop_queries(query_text, spec_refs, identifiers, keywords) if is_multi_hop else []
    if not hops or embedder is None:
        return global_ranked[:n_results]

    hop_lists: list[list[dict[str, Any]]] = []
    for hop_q, hop_specs, hop_idents in hops:
        hop_emb = embedder(hop_q)
        hop_pool = retrieve(
            hop_emb,
            n_results=max(n_results * 2, 10),
            retrieval_depth=retrieval_depth,
            filters=filters,
            persist_path=persist_path,
            collection_name=collection_name,
        )
        for spec in hop_specs:
            doc_ids = doc_map.get(spec["raw"])
            if doc_ids and "document_id" not in (filters or {}):
                doc_filter = dict(filters or {})
                doc_filter["document_id"] = (
                    next(iter(doc_ids)) if len(doc_ids) == 1 else {"$in": sorted(doc_ids)}
                )
                hop_pool.extend(
                    _safe_store_query(store, hop_emb, max(n_results, 6), _where(doc_filter, 0))
                )
        hop_lex = [s["num"] for s in hop_specs if s["raw"] not in doc_map] + [
            i for i in hop_idents if i
        ]
        if hop_lex:
            hop_pool.extend(_lexical_candidates(store, hop_emb, hop_lex, filters, per_token=4))
        hop_lists.append(_merge_candidates(hop_pool, hop_specs, hop_idents, keywords, doc_map))

    # Interleave top hits from each hop round-robin (preferring doc diversity on pass 1),
    # then backfill from global_ranked.
    interleaved: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()
    seen_docs_first_pass: set[str] = set()
    for hop_list in hop_lists:
        picked = None
        for item in hop_list:
            cid = str(item.get("chunk_id") or "")
            did = str((item.get("metadata") or {}).get("document_id") or "")
            if cid and cid not in seen_chunks and (not did or did not in seen_docs_first_pass):
                picked = (cid, did, item)
                break
        if picked is None and hop_list:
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
            if len(interleaved) >= n_results:
                return interleaved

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
                if len(interleaved) >= n_results:
                    return interleaved

    for item in global_ranked:
        cid = str(item.get("chunk_id") or "")
        if cid and cid not in seen_chunks:
            seen_chunks.add(cid)
            interleaved.append(item)
            if len(interleaved) >= n_results:
                break
    return interleaved[:n_results]


__all__ = ["MAX_RETRIEVAL_DEPTH", "retrieve", "retrieve_adaptive"]
