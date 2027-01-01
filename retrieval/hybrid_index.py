"""In-memory hybrid dense + sparse index for low-latency GRAFT retrieval.

Eliminates per-query ``collection.count()`` checks, pure-Python metadata scans,
unconditional sub-window matrix multiplies, and full-corpus matmuls when
filters or spec-ref targets narrow the search space to specific documents.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

from indexing.vector_store.chroma_store import (
    ChromaVectorStore,
    dirty_documents_since,
    store_version,
)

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
_CACHE_EPOCH = 0


@dataclass
class _InFlightBuild:
    done: threading.Event = field(default_factory=threading.Event)
    result: HybridIndex | None = None
    error: BaseException | None = None


_INFLIGHT_BUILDS: dict[tuple[str, str], _InFlightBuild] = {}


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


def compute_leaf_content_hash(chunk_id: str, text: str) -> str:
    """Return a stable SHA-256 digest of ``(chunk_id, sha256(text))``."""
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{chunk_id}\0{text_hash}".encode()).hexdigest()


def compute_corpus_digest(
    leaf_ids: Sequence[str],
    leaf_content_hashes: Sequence[str],
) -> str:
    """Hash every leaf's ``(chunk_id, sha256(text))`` so middle edits never collide."""
    hasher = hashlib.sha256()
    for cid, chash in zip(leaf_ids, leaf_content_hashes, strict=True):
        hasher.update(cid.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(chash.encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _split_subwindow_texts(
    text: str,
    *,
    window_words: int = 40,
    stride_words: int = 20,
) -> list[str]:
    words = text.split()
    if len(words) <= window_words:
        return [text] if words else []
    windows: list[str] = []
    for start in range(0, len(words), stride_words):
        chunk = " ".join(words[start : start + window_words])
        windows.append(chunk)
        if start + window_words >= len(words):
            break
    return windows


def _build_bm25_postings_from_counts(
    token_counts: Sequence[Counter[str]],
    lengths: np.ndarray,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build sorted ``term -> (doc_ids[int32], weights[float32])`` from cached counters."""
    n_docs = len(token_counts)
    if n_docs == 0:
        return {}

    doc_freqs: dict[str, list[tuple[int, int]]] = {}
    for doc_idx, counts in enumerate(token_counts):
        if not counts:
            continue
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


def _tokenize_leaf_batch(
    texts: Sequence[str],
) -> tuple[tuple[Counter[str], ...], np.ndarray]:
    counts: list[Counter[str]] = []
    lengths = np.empty(len(texts), dtype=np.float32)
    for idx, text in enumerate(texts):
        tokens = _tokenize(text)
        lengths[idx] = float(len(tokens))
        counts.append(Counter(tokens))
    lengths.flags.writeable = False
    return tuple(counts), lengths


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
        leaf_content_hashes: Sequence[str] | None = None,
        leaf_token_counts: Sequence[Counter[str]] | None = None,
        leaf_lengths: np.ndarray | None = None,
        subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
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

        if leaf_content_hashes is not None:
            self.leaf_content_hashes: tuple[str, ...] = tuple(leaf_content_hashes)
        else:
            self.leaf_content_hashes = tuple(
                compute_leaf_content_hash(cid, text)
                for cid, text in zip(self.leaf_ids, self.leaf_texts, strict=True)
            )
        self.content_digest: str = compute_corpus_digest(self.leaf_ids, self.leaf_content_hashes)

        if sub_embs is None and subwindow_embedder is not None and self.leaf_texts:
            sub_embs, sub_to_leaf = self._embed_subwindows(self.leaf_texts, subwindow_embedder)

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

        if leaf_token_counts is not None and leaf_lengths is not None:
            self._leaf_token_counts: tuple[Counter[str], ...] = tuple(leaf_token_counts)
            self._leaf_lengths: np.ndarray = np.asarray(leaf_lengths, dtype=np.float32)
        else:
            self._leaf_token_counts, self._leaf_lengths = _tokenize_leaf_batch(self.leaf_texts)

        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = _build_bm25_postings_from_counts(
            self._leaf_token_counts, self._leaf_lengths
        )

    @staticmethod
    def _embed_subwindows(
        texts: Sequence[str],
        embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        *,
        leaf_index_offset: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        win_texts: list[str] = []
        win_owners: list[int] = []
        for local_idx, text in enumerate(texts):
            windows = _split_subwindow_texts(text)
            for w in windows:
                win_texts.append(w)
                win_owners.append(leaf_index_offset + local_idx)
        if not win_texts:
            return _EMPTY_EMBS, _EMPTY_INT32
        vecs = np.asarray(embedder(win_texts), dtype=np.float32)
        return _normalize_matrix(vecs), np.asarray(win_owners, dtype=np.int32)

    def subwindow_cache_key(self, collection_name: str) -> str:
        """Content-addressed cache key covering every leaf's ``(chunk_id, sha256(text))``."""
        return f"{collection_name}:{self.dim}:{len(self.leaf_ids)}:{self.content_digest}"

    def save_subwindow_npz(self, cache_path: Path | str, collection_name: str) -> None:
        """Persist sub-window embeddings alongside the full-corpus content digest."""
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            fingerprint=np.asarray(self.subwindow_cache_key(collection_name)),
            sub_embs=self.sub_embs,
            sub_to_leaf=self.sub_to_leaf,
        )

    def with_loaded_subwindow_npz(
        self,
        cache_path: Path | str,
        collection_name: str,
        *,
        subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    ) -> HybridIndex:
        """Load sub-windows from *cache_path* only if the full content digest matches."""
        path = Path(cache_path)
        expected = self.subwindow_cache_key(collection_name)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                stored_fp = str(data["fingerprint"].item()) if "fingerprint" in data else ""
                if stored_fp == expected:
                    return HybridIndex(
                        leaf_ids=self.leaf_ids,
                        leaf_texts=self.leaf_texts,
                        leaf_metadatas=self.leaf_metadatas,
                        leaf_embs=self.leaf_embs,
                        summary_ids=self.summary_ids,
                        summary_texts=self.summary_texts,
                        summary_metadatas=self.summary_metadatas,
                        summary_embs=self.summary_embs,
                        sub_embs=np.asarray(data["sub_embs"], dtype=np.float32),
                        sub_to_leaf=np.asarray(data["sub_to_leaf"], dtype=np.int32),
                        leaf_content_hashes=self.leaf_content_hashes,
                        leaf_token_counts=self._leaf_token_counts,
                        leaf_lengths=self._leaf_lengths,
                    )
        if subwindow_embedder is None:
            return self
        sub_embs, sub_to_leaf = self._embed_subwindows(self.leaf_texts, subwindow_embedder)
        rebuilt = HybridIndex(
            leaf_ids=self.leaf_ids,
            leaf_texts=self.leaf_texts,
            leaf_metadatas=self.leaf_metadatas,
            leaf_embs=self.leaf_embs,
            summary_ids=self.summary_ids,
            summary_texts=self.summary_texts,
            summary_metadatas=self.summary_metadatas,
            summary_embs=self.summary_embs,
            sub_embs=sub_embs,
            sub_to_leaf=sub_to_leaf,
            leaf_content_hashes=self.leaf_content_hashes,
            leaf_token_counts=self._leaf_token_counts,
            leaf_lengths=self._leaf_lengths,
        )
        rebuilt.save_subwindow_npz(path, collection_name)
        return rebuilt

    @classmethod
    def from_store(
        cls,
        store: ChromaVectorStore,
        *,
        subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
        subwindow_cache_path: Path | str | None = None,
    ) -> HybridIndex:
        """Build a HybridIndex from a ChromaVectorStore's snapshot or collection."""
        snapshot = store._get_dense_snapshot()
        if snapshot is not None and not snapshot.oversized:
            index = cls._partition_records(
                snapshot.ids,
                snapshot.docs,
                snapshot.metadatas,
                snapshot.embs,
                subwindow_embedder=subwindow_embedder if subwindow_cache_path is None else None,
            )
        else:
            raw = store.get_all_records(include_embeddings=True)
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
            index = cls._partition_records(
                raw_ids,
                docs_norm,
                metas_norm,
                np.asarray(raw_embs, dtype=np.float32),
                subwindow_embedder=subwindow_embedder if subwindow_cache_path is None else None,
            )
        if subwindow_cache_path is not None:
            return index.with_loaded_subwindow_npz(
                subwindow_cache_path,
                store.collection_name,
                subwindow_embedder=subwindow_embedder,
            )
        return index

    @staticmethod
    def _split_partition(
        ids: Sequence[str],
        docs: Sequence[str],
        metas: Sequence[Mapping[str, Any]],
        embs: np.ndarray,
    ) -> tuple[
        list[str],
        list[str],
        list[Mapping[str, Any]],
        np.ndarray,
        list[str],
        list[str],
        list[Mapping[str, Any]],
        np.ndarray,
    ]:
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
        return (
            [ids[i] for i in leaf_pos],
            [docs[i] for i in leaf_pos],
            [metas[i] for i in leaf_pos],
            leaf_embs,
            [ids[i] for i in sum_pos],
            [docs[i] for i in sum_pos],
            [metas[i] for i in sum_pos],
            sum_embs,
        )

    @classmethod
    def _partition_records(
        cls,
        ids: Sequence[str],
        docs: Sequence[str],
        metas: Sequence[Mapping[str, Any]],
        embs: np.ndarray,
        *,
        subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    ) -> HybridIndex:
        (
            leaf_ids,
            leaf_texts,
            leaf_metadatas,
            leaf_embs,
            summary_ids,
            summary_texts,
            summary_metadatas,
            summary_embs,
        ) = cls._split_partition(ids, docs, metas, embs)
        return cls(
            leaf_ids=leaf_ids,
            leaf_texts=leaf_texts,
            leaf_metadatas=leaf_metadatas,
            leaf_embs=leaf_embs,
            summary_ids=summary_ids,
            summary_texts=summary_texts,
            summary_metadatas=summary_metadatas,
            summary_embs=summary_embs,
            subwindow_embedder=subwindow_embedder,
        )

    def with_updated_documents(
        self,
        dirty_docs: set[str],
        *,
        ids: Sequence[str],
        docs: Sequence[str],
        metas: Sequence[Mapping[str, Any]],
        embs: np.ndarray,
        subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    ) -> HybridIndex:
        """Return a new HybridIndex replacing only *dirty_docs* without re-tokenizing others."""
        if not dirty_docs:
            return self

        (
            new_leaf_ids,
            new_leaf_texts,
            new_leaf_metas,
            new_leaf_embs,
            new_sum_ids,
            new_sum_texts,
            new_sum_metas,
            new_sum_embs,
        ) = self._split_partition(ids, docs, metas, embs)

        keep_leaf_idx = [
            i
            for i, meta in enumerate(self.leaf_metadatas)
            if str(meta.get("document_id") or "") not in dirty_docs
        ]
        keep_sum_idx = [
            i
            for i, meta in enumerate(self.summary_metadatas)
            if str(meta.get("document_id") or "") not in dirty_docs
        ]

        merged_leaf_ids: list[str] = [self.leaf_ids[i] for i in keep_leaf_idx]
        merged_leaf_texts: list[str] = [self.leaf_texts[i] for i in keep_leaf_idx]
        merged_leaf_metas: list[Mapping[str, Any]] = [self.leaf_metadatas[i] for i in keep_leaf_idx]
        merged_hashes: list[str] = [self.leaf_content_hashes[i] for i in keep_leaf_idx]
        merged_counts: list[Counter[str]] = [self._leaf_token_counts[i] for i in keep_leaf_idx]
        merged_lengths: list[float] = [float(self._leaf_lengths[i]) for i in keep_leaf_idx]

        # Preserve existing sub-window vectors for untouched leaves (no re-embedding)
        sub_blocks: list[np.ndarray] = []
        sub_owners: list[np.ndarray] = []
        for new_pos, old_pos in enumerate(keep_leaf_idx):
            sub_idx = self.leaf_to_sub_indices[old_pos]
            if sub_idx.size > 0 and self.sub_embs.shape[0] > 0:
                sub_blocks.append(self.sub_embs[sub_idx])
                sub_owners.append(np.full(sub_idx.size, new_pos, dtype=np.int32))

        # Only tokenize / sub-window-embed dirty leaves whose content hash actually changed
        pending_win_texts: list[str] = []
        pending_win_owners: list[int] = []
        for cid, text, meta in zip(new_leaf_ids, new_leaf_texts, new_leaf_metas, strict=True):
            leaf_pos = len(merged_leaf_ids)
            chash = compute_leaf_content_hash(cid, text)
            prev_pos = self.id_to_leaf_idx.get(cid)
            merged_leaf_ids.append(cid)
            merged_leaf_texts.append(text)
            merged_leaf_metas.append(meta)
            merged_hashes.append(chash)

            if prev_pos is not None and self.leaf_content_hashes[prev_pos] == chash:
                merged_counts.append(self._leaf_token_counts[prev_pos])
                merged_lengths.append(float(self._leaf_lengths[prev_pos]))
                sub_idx = self.leaf_to_sub_indices[prev_pos]
                if sub_idx.size > 0 and self.sub_embs.shape[0] > 0:
                    sub_blocks.append(self.sub_embs[sub_idx])
                    sub_owners.append(np.full(sub_idx.size, leaf_pos, dtype=np.int32))
            else:
                tokens = _tokenize(text)
                merged_counts.append(Counter(tokens))
                merged_lengths.append(float(len(tokens)))
                if subwindow_embedder is not None:
                    for w in _split_subwindow_texts(text):
                        pending_win_texts.append(w)
                        pending_win_owners.append(leaf_pos)

        if pending_win_texts and subwindow_embedder is not None:
            new_sub_vecs = _normalize_matrix(
                np.asarray(subwindow_embedder(pending_win_texts), dtype=np.float32)
            )
            if new_sub_vecs.size > 0:
                sub_blocks.append(new_sub_vecs)
                sub_owners.append(np.asarray(pending_win_owners, dtype=np.int32))

        kept_leaf_embs = self.leaf_embs[keep_leaf_idx] if keep_leaf_idx else _EMPTY_EMBS
        norm_new_leaf_embs = _normalize_matrix(new_leaf_embs)
        if kept_leaf_embs.size > 0 and norm_new_leaf_embs.size > 0:
            merged_leaf_embs = np.vstack((kept_leaf_embs, norm_new_leaf_embs))
        elif kept_leaf_embs.size > 0:
            merged_leaf_embs = kept_leaf_embs
        else:
            merged_leaf_embs = norm_new_leaf_embs

        kept_sum_embs = self.summary_embs[keep_sum_idx] if keep_sum_idx else _EMPTY_EMBS
        norm_new_sum_embs = _normalize_matrix(new_sum_embs)
        if kept_sum_embs.size > 0 and norm_new_sum_embs.size > 0:
            merged_sum_embs = np.vstack((kept_sum_embs, norm_new_sum_embs))
        elif kept_sum_embs.size > 0:
            merged_sum_embs = kept_sum_embs
        else:
            merged_sum_embs = norm_new_sum_embs

        merged_sum_ids = [self.summary_ids[i] for i in keep_sum_idx] + new_sum_ids
        merged_sum_texts = [self.summary_texts[i] for i in keep_sum_idx] + new_sum_texts
        merged_sum_metas: list[Mapping[str, Any]] = [
            self.summary_metadatas[i] for i in keep_sum_idx
        ] + new_sum_metas

        merged_sub_embs = np.vstack(sub_blocks) if sub_blocks else _EMPTY_EMBS
        merged_sub_to_leaf = np.concatenate(sub_owners) if sub_owners else _EMPTY_INT32
        lengths_arr = np.asarray(merged_lengths, dtype=np.float32)
        lengths_arr.flags.writeable = False

        return HybridIndex(
            leaf_ids=merged_leaf_ids,
            leaf_texts=merged_leaf_texts,
            leaf_metadatas=merged_leaf_metas,
            leaf_embs=merged_leaf_embs,
            summary_ids=merged_sum_ids,
            summary_texts=merged_sum_texts,
            summary_metadatas=merged_sum_metas,
            summary_embs=merged_sum_embs,
            sub_embs=merged_sub_embs,
            sub_to_leaf=merged_sub_to_leaf,
            leaf_content_hashes=merged_hashes,
            leaf_token_counts=merged_counts,
            leaf_lengths=lengths_arr,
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

    def score_leaves_batch(
        self,
        q_vecs: np.ndarray,
        *,
        candidate_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score a batch of pre-normalized query vectors ``(H, D)`` in one BLAS GEMM."""
        q_mat = np.asarray(q_vecs, dtype=np.float32)
        if q_mat.ndim != 2 or q_mat.shape[0] == 0:
            return _EMPTY_INT32, np.empty((0, 0), dtype=np.float32)
        n_queries = int(q_mat.shape[0])
        if self.leaf_embs.shape[0] == 0:
            return _EMPTY_INT32, np.empty((n_queries, 0), dtype=np.float32)
        if candidate_indices is not None:
            if candidate_indices.size == 0:
                return _EMPTY_INT32, np.empty((n_queries, 0), dtype=np.float32)
            row_ids = candidate_indices
            scores = np.asarray(self.leaf_embs[row_ids] @ q_mat.T, dtype=np.float32).T
            return row_ids, np.ascontiguousarray(scores)
        n_leaves = int(self.leaf_embs.shape[0])
        row_ids = np.arange(n_leaves, dtype=np.int32)
        scores = np.asarray(self.leaf_embs @ q_mat.T, dtype=np.float32).T
        return row_ids, np.ascontiguousarray(scores)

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
    global _CACHE_EPOCH
    with _HYBRID_CACHE_LOCK:
        _CACHE_EPOCH += 1
        _HYBRID_INDEX_CACHE.clear()


def _build_or_update_index(
    store: ChromaVectorStore,
    resolved: str,
    cname: str,
    *,
    previous: HybridIndex | None,
    previous_ver: int,
    subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    subwindow_cache_path: Path | str | None = None,
) -> tuple[int, HybridIndex]:
    target_ver = store_version(resolved, cname)
    if previous is not None:
        dirty_docs = dirty_documents_since(resolved, cname, previous_ver)
        if dirty_docs is not None:
            if not dirty_docs:
                return target_ver, previous
            raw = store.get_records_for_documents(dirty_docs, include_embeddings=True)
            raw_ids = raw.get("ids") or []
            raw_docs = raw.get("documents") or []
            raw_metas = raw.get("metadatas") or []
            raw_embs = raw.get("embeddings")
            if raw_ids and raw_embs is not None:
                docs_norm = [
                    raw_docs[i] if i < len(raw_docs) and raw_docs[i] is not None else ""
                    for i in range(len(raw_ids))
                ]
                metas_norm: list[Mapping[str, Any]] = [
                    raw_metas[i] if i < len(raw_metas) and raw_metas[i] is not None else {}
                    for i in range(len(raw_ids))
                ]
                updated = previous.with_updated_documents(
                    dirty_docs,
                    ids=raw_ids,
                    docs=docs_norm,
                    metas=metas_norm,
                    embs=np.asarray(raw_embs, dtype=np.float32),
                    subwindow_embedder=subwindow_embedder,
                )
                if subwindow_cache_path is not None:
                    updated.save_subwindow_npz(subwindow_cache_path, cname)
                return target_ver, updated
            return target_ver, previous.with_updated_documents(
                dirty_docs, ids=(), docs=(), metas=(), embs=_EMPTY_EMBS
            )

    built = HybridIndex.from_store(
        store,
        subwindow_embedder=subwindow_embedder,
        subwindow_cache_path=subwindow_cache_path,
    )
    return target_ver, built


def _run_single_flight_build(
    key: tuple[str, str],
    store: ChromaVectorStore,
    inflight: _InFlightBuild,
    epoch: int,
    *,
    previous: HybridIndex | None,
    previous_ver: int,
    subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    subwindow_cache_path: Path | str | None = None,
) -> HybridIndex:
    resolved, cname = key
    try:
        target_ver, index = _build_or_update_index(
            store,
            resolved,
            cname,
            previous=previous,
            previous_ver=previous_ver,
            subwindow_embedder=subwindow_embedder,
            subwindow_cache_path=subwindow_cache_path,
        )
        fp = _sqlite_fingerprint(Path(resolved))
        now = time.monotonic()
        with _HYBRID_CACHE_LOCK:
            if epoch == _CACHE_EPOCH:
                _HYBRID_INDEX_CACHE[key] = (target_ver, now, fp, index)
        inflight.result = index
        return index
    except BaseException as exc:
        inflight.error = exc
        raise
    finally:
        with _HYBRID_CACHE_LOCK:
            if _INFLIGHT_BUILDS.get(key) is inflight:
                _INFLIGHT_BUILDS.pop(key, None)
        inflight.done.set()


def get_hybrid_index(
    store: ChromaVectorStore,
    *,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
    allow_stale_during_rebuild: bool = False,
    subwindow_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    subwindow_cache_path: Path | str | None = None,
) -> HybridIndex:
    """Return a cached :class:`HybridIndex` with single-flight + incremental updates."""
    resolved = str(Path(persist_path if persist_path is not None else store.persist_path).resolve())
    cname = str(collection_name if collection_name is not None else store.collection_name)
    key = (resolved, cname)
    ver = store_version(resolved, cname)
    now = time.monotonic()

    previous: HybridIndex | None = None
    previous_ver = -1
    inflight_to_wait: _InFlightBuild | None = None
    new_inflight: _InFlightBuild | None = None
    epoch = 0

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
            previous = index
            previous_ver = cached_ver

            if allow_stale_during_rebuild:
                if key not in _INFLIGHT_BUILDS:
                    bg_inflight = _InFlightBuild()
                    _INFLIGHT_BUILDS[key] = bg_inflight
                    bg_epoch = _CACHE_EPOCH
                    thread = threading.Thread(
                        target=_run_single_flight_build,
                        args=(key, store, bg_inflight, bg_epoch),
                        kwargs={
                            "previous": previous,
                            "previous_ver": previous_ver,
                            "subwindow_embedder": subwindow_embedder,
                            "subwindow_cache_path": subwindow_cache_path,
                        },
                        daemon=True,
                    )
                    thread.start()
                return previous

        existing_inflight = _INFLIGHT_BUILDS.get(key)
        if existing_inflight is not None:
            inflight_to_wait = existing_inflight
        else:
            new_inflight = _InFlightBuild()
            _INFLIGHT_BUILDS[key] = new_inflight
            epoch = _CACHE_EPOCH

    if inflight_to_wait is not None:
        inflight_to_wait.done.wait()
        if inflight_to_wait.error is not None:
            raise inflight_to_wait.error
        assert inflight_to_wait.result is not None
        return inflight_to_wait.result

    assert new_inflight is not None
    return _run_single_flight_build(
        key,
        store,
        new_inflight,
        epoch,
        previous=previous,
        previous_ver=previous_ver,
        subwindow_embedder=subwindow_embedder,
        subwindow_cache_path=subwindow_cache_path,
    )


__all__ = [
    "HybridIndex",
    "clear_hybrid_index_cache",
    "compute_corpus_digest",
    "compute_leaf_content_hash",
    "get_hybrid_index",
    "normalize_query_vec",
]
