"""In-memory hybrid dense + sparse index for low-latency GRAFT retrieval.

Eliminates per-query ``collection.count()`` checks, pure-Python metadata scans,
unconditional sub-window matrix multiplies, and full-corpus matmuls when
filters or spec-ref targets narrow the search space to specific documents.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

from indexing.vector_store.chroma_store import ChromaVectorStore, store_version

_EMPTY_INT32 = np.empty(0, dtype=np.int32)
_EMPTY_FLOAT32 = np.empty(0, dtype=np.float32)
_EMPTY_EMBS = np.empty((0, 0), dtype=np.float32)
_EMPTY_EMBS.flags.writeable = False

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")
_CROSS_PROC_CHECK_INTERVAL_S = 1.0

_HYBRID_CACHE_LOCK = threading.Lock()
_HYBRID_INDEX_CACHE: dict[
    tuple[str, str],
    tuple[int, float, tuple[int, int] | None, HybridIndex],
] = {}


def normalize_query_vec(query_embedding: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a contiguous L2-normalized float32 query vector."""
    arr = np.asarray(query_embedding, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        return arr.reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        return np.ascontiguousarray(arr / norm, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_matrix(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return _EMPTY_EMBS
    if arr.ndim != 2:
        raise ValueError("embedding matrix must be 2-dimensional")
    contiguous = np.ascontiguousarray(arr, dtype=np.float32)
    norms = np.linalg.norm(contiguous, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    out = np.ascontiguousarray(contiguous / safe_norms, dtype=np.float32)
    out.flags.writeable = False
    return out


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _meta_eq(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return bool(left == right)


def _matches_filters(meta: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, cond in filters.items():
        if key == "$and":
            if not isinstance(cond, Sequence) or isinstance(cond, (str, bytes)):
                return False
            if not all(isinstance(sub, Mapping) and _matches_filters(meta, sub) for sub in cond):
                return False
            continue
        if key == "$or":
            if not isinstance(cond, Sequence) or isinstance(cond, (str, bytes)):
                return False
            if not any(isinstance(sub, Mapping) and _matches_filters(meta, sub) for sub in cond):
                return False
            continue
        val = meta.get(key)
        if isinstance(cond, Mapping):
            for op, target in cond.items():
                if op == "$eq":
                    if val is None or not _meta_eq(val, target):
                        return False
                elif op == "$in":
                    if not isinstance(target, Sequence) or isinstance(target, (str, bytes)):
                        return False
                    if val is None or not any(_meta_eq(val, item) for item in target):
                        return False
                elif op in ("$gt", "$gte", "$lt", "$lte"):
                    if not _is_real_number(val) or not _is_real_number(target):
                        return False
                    if (
                        (op == "$gt" and not (val > target))
                        or (op == "$gte" and not (val >= target))
                        or (op == "$lt" and not (val < target))
                        or (op == "$lte" and not (val <= target))
                    ):
                        return False
                else:
                    return False
        elif val is None or not _meta_eq(val, cond):
            return False
    return True


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _build_bm25_postings(
    texts: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build sorted ``term -> (doc_ids[int32], weights[float32])`` BM25 postings."""
    n_docs = len(texts)
    if n_docs == 0:
        return {}

    doc_freqs: dict[str, list[tuple[int, int]]] = {}
    lengths = np.empty(n_docs, dtype=np.float32)
    for doc_idx, text in enumerate(texts):
        tokens = _tokenize(text)
        lengths[doc_idx] = float(len(tokens))
        if not tokens:
            continue
        counts = Counter(tokens)
        for term, tf in counts.items():
            doc_freqs.setdefault(term, []).append((doc_idx, tf))

    avg_dl = float(lengths.mean()) if n_docs > 0 else 1.0
    if avg_dl <= 0.0:
        avg_dl = 1.0

    postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for term, entries in doc_freqs.items():
        df = len(entries)
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        if idf <= 0.0:
            continue
        doc_ids = np.asarray([e[0] for e in entries], dtype=np.int32)
        tfs = np.asarray([e[1] for e in entries], dtype=np.float32)
        dls = lengths[doc_ids]
        denom = tfs + k1 * (1.0 - b + b * (dls / avg_dl))
        weights = np.asarray(idf * ((tfs * (k1 + 1.0)) / np.maximum(denom, 1e-6)), dtype=np.float32)
        doc_ids.flags.writeable = False
        weights.flags.writeable = False
        postings[term] = (doc_ids, weights)
    return postings


class HybridIndex:
    """Versioned in-memory leaf/summary/sub-window dense & sparse index."""

    def __init__(
        self,
        *,
        leaf_ids: Sequence[str],
        leaf_texts: Sequence[str],
        leaf_metadatas: Sequence[Mapping[str, Any]],
        leaf_embs: np.ndarray,
        summary_ids: Sequence[str] = (),
        summary_texts: Sequence[str] = (),
        summary_metadatas: Sequence[Mapping[str, Any]] = (),
        summary_embs: np.ndarray | None = None,
        sub_embs: np.ndarray | None = None,
        sub_to_leaf: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.leaf_ids: tuple[str, ...] = tuple(str(cid) for cid in leaf_ids)
        self.leaf_texts: tuple[str, ...] = tuple(str(t) for t in leaf_texts)
        self.leaf_metadatas: tuple[dict[str, Any], ...] = tuple(dict(m) for m in leaf_metadatas)
        self.leaf_embs: np.ndarray = _normalize_matrix(leaf_embs)

        self.summary_ids: tuple[str, ...] = tuple(str(cid) for cid in summary_ids)
        self.summary_texts: tuple[str, ...] = tuple(str(t) for t in summary_texts)
        self.summary_metadatas: tuple[dict[str, Any], ...] = tuple(
            dict(m) for m in summary_metadatas
        )
        self.summary_embs: np.ndarray = (
            _normalize_matrix(summary_embs) if summary_embs is not None else _EMPTY_EMBS
        )

        self.sub_embs: np.ndarray = (
            _normalize_matrix(sub_embs) if sub_embs is not None else _EMPTY_EMBS
        )
        self.sub_to_leaf: np.ndarray = (
            np.asarray(sub_to_leaf, dtype=np.int32) if sub_to_leaf is not None else _EMPTY_INT32
        )

        self.dim: int = (
            int(self.leaf_embs.shape[1])
            if self.leaf_embs.ndim == 2 and self.leaf_embs.shape[0] > 0
            else (
                int(self.summary_embs.shape[1])
                if self.summary_embs.ndim == 2 and self.summary_embs.shape[0] > 0
                else 0
            )
        )

        # Precompute inverted metadata indices for O(1) filter lookups
        doc_leaf_lists: dict[str, list[int]] = {}
        self.id_to_leaf_idx: dict[str, int] = {}
        for idx, (cid, meta) in enumerate(zip(self.leaf_ids, self.leaf_metadatas, strict=True)):
            self.id_to_leaf_idx[cid] = idx
            did = meta.get("document_id")
            if isinstance(did, str) and did:
                doc_leaf_lists.setdefault(did, []).append(idx)
        self.doc_to_leaf_indices: dict[str, np.ndarray] = {
            did: np.asarray(idxs, dtype=np.int32) for did, idxs in doc_leaf_lists.items()
        }

        level_sum_lists: dict[int, list[int]] = {}
        doc_sum_lists: dict[str, list[int]] = {}
        self.id_to_summary_idx: dict[str, int] = {}
        for idx, (cid, meta) in enumerate(
            zip(self.summary_ids, self.summary_metadatas, strict=True)
        ):
            self.id_to_summary_idx[cid] = idx
            lvl = meta.get("level")
            if _is_strict_int(lvl):
                level_sum_lists.setdefault(int(lvl), []).append(idx)
            did = meta.get("document_id")
            if isinstance(did, str) and did:
                doc_sum_lists.setdefault(did, []).append(idx)
        self.level_to_summary_indices: dict[int, np.ndarray] = {
            lvl: np.asarray(idxs, dtype=np.int32) for lvl, idxs in level_sum_lists.items()
        }
        self.doc_to_summary_indices: dict[str, np.ndarray] = {
            did: np.asarray(idxs, dtype=np.int32) for did, idxs in doc_sum_lists.items()
        }

        leaf_to_subs: dict[int, list[int]] = {}
        for sub_idx, leaf_idx in enumerate(self.sub_to_leaf):
            leaf_to_subs.setdefault(int(leaf_idx), []).append(sub_idx)
        self.leaf_to_sub_indices: list[np.ndarray] = [
            np.asarray(leaf_to_subs.get(i, ()), dtype=np.int32) for i in range(len(self.leaf_ids))
        ]

        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = _build_bm25_postings(
            self.leaf_texts
        )

    @classmethod
    def from_store(cls, store: ChromaVectorStore) -> HybridIndex:
        """Build a HybridIndex from a ChromaVectorStore's snapshot or collection."""
        snapshot = store._get_dense_snapshot()
        if snapshot is not None and not snapshot.oversized:
            ids: Sequence[str] = snapshot.ids
            docs: Sequence[str] = snapshot.docs
            metas: Sequence[Mapping[str, Any]] = snapshot.metadatas
            embs: np.ndarray = snapshot.embs
            return cls._partition_records(ids, docs, metas, embs)

        raw = store._collection.get(include=["documents", "metadatas", "embeddings"])
        raw_ids = raw.get("ids") or []
        raw_docs = raw.get("documents") or []
        raw_metas = raw.get("metadatas") or []
        raw_embs = raw.get("embeddings")
        if not raw_ids or raw_embs is None:
            return cls(leaf_ids=(), leaf_texts=(), leaf_metadatas=(), leaf_embs=_EMPTY_EMBS)
        docs_norm = [
            raw_docs[i] if i < len(raw_docs) and raw_docs[i] is not None else ""
            for i in range(len(raw_ids))
        ]
        metas_norm: list[Mapping[str, Any]] = [
            raw_metas[i] if i < len(raw_metas) and raw_metas[i] is not None else {}
            for i in range(len(raw_ids))
        ]
        return cls._partition_records(
            raw_ids, docs_norm, metas_norm, np.asarray(raw_embs, dtype=np.float32)
        )

    @classmethod
    def _partition_records(
        cls,
        ids: Sequence[str],
        docs: Sequence[str],
        metas: Sequence[Mapping[str, Any]],
        embs: np.ndarray,
    ) -> HybridIndex:
        leaf_pos: list[int] = []
        sum_pos: list[int] = []
        for idx, meta in enumerate(metas):
            lvl = meta.get("level", 0)
            if _is_strict_int(lvl) and lvl > 0:
                sum_pos.append(idx)
            else:
                leaf_pos.append(idx)

        leaf_embs = embs[leaf_pos] if leaf_pos and embs.size > 0 else _EMPTY_EMBS
        sum_embs = embs[sum_pos] if sum_pos and embs.size > 0 else _EMPTY_EMBS
        return cls(
            leaf_ids=[ids[i] for i in leaf_pos],
            leaf_texts=[docs[i] for i in leaf_pos],
            leaf_metadatas=[metas[i] for i in leaf_pos],
            leaf_embs=leaf_embs,
            summary_ids=[ids[i] for i in sum_pos],
            summary_texts=[docs[i] for i in sum_pos],
            summary_metadatas=[metas[i] for i in sum_pos],
            summary_embs=sum_embs,
        )

    def resolve_leaf_indices(self, filters: Mapping[str, Any] | None) -> np.ndarray | None:
        """Return int32 leaf indices for *filters*, or ``None`` when unfiltered."""
        if not filters:
            return None

        seed = self._seed_doc_indices(filters, self.doc_to_leaf_indices)
        if seed is not None:
            if seed.size == 0 or (len(filters) == 1 and "document_id" in filters):
                return seed
            rest = {k: v for k, v in filters.items() if k != "document_id"}
            if not rest:
                return seed
            matched = [int(i) for i in seed if _matches_filters(self.leaf_metadatas[int(i)], rest)]
            return np.asarray(matched, dtype=np.int32) if matched else _EMPTY_INT32

        matched = [
            i for i, meta in enumerate(self.leaf_metadatas) if _matches_filters(meta, filters)
        ]
        return np.asarray(matched, dtype=np.int32) if matched else _EMPTY_INT32

    def filter_mask(self, filters: Mapping[str, Any] | None) -> np.ndarray | None:
        """Return a boolean mask over leaves backed by O(1) index lookup."""
        idxs = self.resolve_leaf_indices(filters)
        if idxs is None:
            return None
        mask = np.zeros(len(self.leaf_ids), dtype=bool)
        if idxs.size > 0:
            mask[idxs] = True
        return mask

    def resolve_summary_indices(
        self,
        *,
        max_level: int | None = None,
        levels: Sequence[int] | None = None,
        filters: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        """Return int32 summary indices matching *levels*/*max_level* and *filters*."""
        if not self.summary_ids:
            return _EMPTY_INT32

        level_cand: np.ndarray | None = None
        if levels is not None:
            parts = [
                self.level_to_summary_indices[lvl]
                for lvl in levels
                if lvl in self.level_to_summary_indices
            ]
            level_cand = (
                parts[0] if len(parts) == 1 else (np.concatenate(parts) if parts else _EMPTY_INT32)
            )
        elif max_level is not None:
            parts = [
                idxs for lvl, idxs in self.level_to_summary_indices.items() if lvl <= max_level
            ]
            level_cand = (
                parts[0] if len(parts) == 1 else (np.concatenate(parts) if parts else _EMPTY_INT32)
            )

        if level_cand is not None and level_cand.size == 0:
            return _EMPTY_INT32

        doc_cand = self._seed_doc_indices(filters, self.doc_to_summary_indices) if filters else None
        if doc_cand is not None and doc_cand.size == 0:
            return _EMPTY_INT32

        if level_cand is not None and doc_cand is not None:
            cand = np.intersect1d(level_cand, doc_cand, assume_unique=True)
        elif level_cand is not None:
            cand = level_cand
        elif doc_cand is not None:
            cand = doc_cand
        else:
            cand = None

        if not filters:
            return cand
        rest = {k: v for k, v in filters.items() if k != "document_id"}
        if not rest and cand is not None:
            return cand

        pool: Sequence[int] | np.ndarray = range(len(self.summary_ids)) if cand is None else cand
        matched = [int(i) for i in pool if _matches_filters(self.summary_metadatas[int(i)], rest)]
        return np.asarray(matched, dtype=np.int32) if matched else _EMPTY_INT32

    @staticmethod
    def _seed_doc_indices(
        filters: Mapping[str, Any],
        doc_map: Mapping[str, np.ndarray],
    ) -> np.ndarray | None:
        doc_cond = filters.get("document_id")
        if isinstance(doc_cond, str):
            return doc_map.get(doc_cond, _EMPTY_INT32)
        if isinstance(doc_cond, Mapping) and len(doc_cond) == 1 and "$in" in doc_cond:
            raw_docs = doc_cond["$in"]
            if isinstance(raw_docs, Sequence) and not isinstance(raw_docs, (str, bytes)):
                parts = [doc_map[d] for d in raw_docs if isinstance(d, str) and d in doc_map]
                if not parts:
                    return _EMPTY_INT32
                return parts[0] if len(parts) == 1 else np.concatenate(parts)
        return None

    def score_leaves(
        self,
        q_vec: np.ndarray,
        *,
        candidate_indices: np.ndarray | None = None,
        use_subwindows: bool = False,
        subwindow_threshold: float = 0.45,
        top_m_leaves: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score leaves (sliced by *candidate_indices*) with coarse-to-fine sub-windows."""
        if candidate_indices is not None:
            if candidate_indices.size == 0 or self.leaf_embs.shape[0] == 0:
                return _EMPTY_INT32, _EMPTY_FLOAT32
            leaf_scores = np.asarray(self.leaf_embs[candidate_indices] @ q_vec, dtype=np.float32)
            out_ids = candidate_indices
        else:
            n_leaves = int(self.leaf_embs.shape[0])
            if n_leaves == 0:
                return _EMPTY_INT32, _EMPTY_FLOAT32
            leaf_scores = np.asarray(self.leaf_embs @ q_vec, dtype=np.float32)
            out_ids = np.arange(n_leaves, dtype=np.int32)

        if self.sub_embs.shape[0] == 0:
            return out_ids, leaf_scores

        top1 = float(leaf_scores.max())
        if not use_subwindows and top1 >= subwindow_threshold:
            return out_ids, leaf_scores

        m = min(max(1, top_m_leaves), int(leaf_scores.size))
        top_local = (
            np.arange(m, dtype=np.intp)
            if m == int(leaf_scores.size)
            else np.argpartition(-leaf_scores, m - 1)[:m]
        )
        top_leaf_ids = out_ids[top_local]
        sub_batches = [self.leaf_to_sub_indices[int(lid)] for lid in top_leaf_ids]
        non_empty = [b for b in sub_batches if b.size > 0]
        if non_empty:
            sub_idx = np.concatenate(non_empty)
            sub_scores = np.asarray(self.sub_embs[sub_idx] @ q_vec, dtype=np.float32)
            offset = 0
            for pos, batch in zip(top_local, sub_batches, strict=True):
                n_sub = int(batch.size)
                if n_sub > 0:
                    sub_max = float(sub_scores[offset : offset + n_sub].max())
                    if sub_max > float(leaf_scores[pos]):
                        leaf_scores[pos] = sub_max
                    offset += n_sub

        return out_ids, leaf_scores

    def leaf_similarity_vector(
        self,
        query_embedding: Sequence[float] | np.ndarray,
        *,
        candidate_indices: np.ndarray | None = None,
        use_subwindows: bool = False,
        subwindow_threshold: float = 0.45,
        top_m_leaves: int = 64,
        already_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute leaf similarities, reusing pre-normalized *query_embedding* when flagged."""
        q_vec = (
            np.asarray(query_embedding, dtype=np.float32)
            if already_normalized
            else normalize_query_vec(query_embedding)
        )
        return self.score_leaves(
            q_vec,
            candidate_indices=candidate_indices,
            use_subwindows=use_subwindows,
            subwindow_threshold=subwindow_threshold,
            top_m_leaves=top_m_leaves,
        )

    def score_summaries(
        self,
        q_vec: np.ndarray,
        *,
        candidate_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score summary nodes using pre-normalized *q_vec*."""
        if candidate_indices is not None:
            if candidate_indices.size == 0 or self.summary_embs.shape[0] == 0:
                return _EMPTY_INT32, _EMPTY_FLOAT32
            scores = np.asarray(self.summary_embs[candidate_indices] @ q_vec, dtype=np.float32)
            return candidate_indices, scores
        n_sums = int(self.summary_embs.shape[0])
        if n_sums == 0:
            return _EMPTY_INT32, _EMPTY_FLOAT32
        scores = np.asarray(self.summary_embs @ q_vec, dtype=np.float32)
        return np.arange(n_sums, dtype=np.int32), scores

    def summary_similarity_vector(
        self,
        query_embedding: Sequence[float] | np.ndarray,
        *,
        candidate_indices: np.ndarray | None = None,
        already_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute summary similarities, reusing pre-normalized vectors when flagged."""
        q_vec = (
            np.asarray(query_embedding, dtype=np.float32)
            if already_normalized
            else normalize_query_vec(query_embedding)
        )
        return self.score_summaries(q_vec, candidate_indices=candidate_indices)

    def bm25_scores(
        self,
        query_tokens: Sequence[str],
        candidate_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Accumulate sparse BM25 scores over *candidate_indices* (or full leaf corpus)."""
        n_cands = len(self.leaf_ids) if candidate_indices is None else int(candidate_indices.size)
        scores = np.zeros(n_cands, dtype=np.float32)
        if n_cands == 0 or not query_tokens:
            return scores

        seen_terms: set[str] = set()
        if candidate_indices is None:
            for raw_tok in query_tokens:
                term = raw_tok.lower()
                if term in seen_terms:
                    continue
                seen_terms.add(term)
                posting = self.postings.get(term)
                if posting is not None:
                    doc_ids, weights = posting
                    scores[doc_ids] += weights
            return scores

        for raw_tok in query_tokens:
            term = raw_tok.lower()
            if term in seen_terms:
                continue
            seen_terms.add(term)
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, weights = posting
            if doc_ids.size == 0:
                continue
            pos = np.searchsorted(doc_ids, candidate_indices)
            clamped = np.minimum(pos, doc_ids.size - 1)
            valid = (pos < doc_ids.size) & (doc_ids[clamped] == candidate_indices)
            if np.any(valid):
                scores[valid] += weights[clamped[valid]]
        return scores

    def gather_top_k(
        self,
        row_ids: np.ndarray,
        scores: np.ndarray,
        n_results: int,
        *,
        is_summary: bool = False,
    ) -> list[dict[str, Any]]:
        """Select top-*n_results* hits sorted by descending score without full sort."""
        total = int(scores.size)
        if total == 0 or n_results < 1:
            return []
        limit = min(n_results, total)
        if limit == total:
            order = np.argsort(-scores, kind="stable")
        else:
            cand = np.argpartition(-scores, limit - 1)[:limit]
            order = cand[np.argsort(-scores[cand], kind="stable")]

        ids_tuple = self.summary_ids if is_summary else self.leaf_ids
        texts_tuple = self.summary_texts if is_summary else self.leaf_texts
        metas_tuple = self.summary_metadatas if is_summary else self.leaf_metadatas

        hits: list[dict[str, Any]] = []
        for local_idx in order:
            pos = int(local_idx)
            row = int(row_ids[pos])
            sim = float(scores[pos])
            dist = max(0.0, min(2.0, 1.0 - sim))
            hits.append(
                {
                    "chunk_id": ids_tuple[row],
                    "text": texts_tuple[row],
                    "distance": dist,
                    "score": 1.0 - dist,
                    "metadata": dict(metas_tuple[row]),
                }
            )
        return hits

    def candidate_doc_ids_for_specs(
        self,
        spec_refs: Sequence[Mapping[str, str]],
        filters: Mapping[str, Any] | None = None,
    ) -> dict[str, set[str]]:
        """Map spec references (e.g. ``RFC 793``) to matching stored ``document_id``s."""
        if not spec_refs:
            return {}
        if filters and "document_id" in filters:
            cand_idx = self.resolve_leaf_indices(filters)
            if cand_idx is None:
                all_docs = set(self.doc_to_leaf_indices)
            else:
                all_docs = {
                    str(self.leaf_metadatas[int(i)].get("document_id"))
                    for i in cand_idx
                    if self.leaf_metadatas[int(i)].get("document_id")
                }
        else:
            all_docs = set(self.doc_to_leaf_indices) | set(self.doc_to_summary_indices)

        matched: dict[str, set[str]] = {}
        for spec in spec_refs:
            compact = spec["compact"]
            num = spec["num"]
            prefix = spec["prefix"]
            hits = {
                did
                for did in all_docs
                if compact in did.lower()
                or (prefix == "sp" and num.replace("-", "_") in did.lower())
            }
            if hits:
                matched[spec["raw"]] = hits
        return matched


def _sqlite_fingerprint(persist_path: Path) -> tuple[int, int] | None:
    db_file = persist_path / "chroma.sqlite3"
    try:
        st = db_file.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def clear_hybrid_index_cache() -> None:
    """Drop all cached :class:`HybridIndex` instances."""
    with _HYBRID_CACHE_LOCK:
        _HYBRID_INDEX_CACHE.clear()


def get_hybrid_index(
    store: ChromaVectorStore,
    *,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
) -> HybridIndex:
    """Return a cached :class:`HybridIndex` without calling ``collection.count()`` on hits."""
    resolved = str(Path(persist_path if persist_path is not None else store.persist_path).resolve())
    cname = str(collection_name if collection_name is not None else store.collection_name)
    key = (resolved, cname)
    ver = store_version(resolved, cname)
    now = time.monotonic()

    with _HYBRID_CACHE_LOCK:
        cached = _HYBRID_INDEX_CACHE.get(key)
        if cached is not None:
            cached_ver, last_stat_ts, cached_fp, index = cached
            if cached_ver == ver:
                if now - last_stat_ts < _CROSS_PROC_CHECK_INTERVAL_S:
                    return index
                fp = _sqlite_fingerprint(Path(resolved))
                if fp == cached_fp:
                    _HYBRID_INDEX_CACHE[key] = (cached_ver, now, cached_fp, index)
                    return index

    index = HybridIndex.from_store(store)
    fp = _sqlite_fingerprint(Path(resolved))
    with _HYBRID_CACHE_LOCK:
        _HYBRID_INDEX_CACHE[key] = (ver, now, fp, index)
    return index


__all__ = [
    "HybridIndex",
    "clear_hybrid_index_cache",
    "get_hybrid_index",
    "normalize_query_vec",
]
