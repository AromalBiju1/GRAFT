"""Persistent ChromaDB storage for precomputed GRAFT tree-node embeddings."""

from __future__ import annotations

import gc
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard, TypeVar, cast

import chromadb
import numpy as np

if TYPE_CHECKING:
    from chromadb.api.types import Include, Where

DEFAULT_PERSIST_PATH = Path(".graft/chroma")
DEFAULT_COLLECTION_NAME = "graft_tree_nodes"
#: Maximum collection size served from contiguous L2-normalized float32 NumPy
#: arrays. Larger collections fall back to Chroma HNSW (keeping memory bounded).
DENSE_CACHE_MAX_NODES = 100_000

_EMPTY_INT32 = np.empty(0, dtype=np.int32)
_EMPTY_EMBS = np.empty((0, 0), dtype=np.float32)
_EMPTY_EMBS.flags.writeable = False
_T = TypeVar("_T")


def _is_stale_hnsw_error(exc: BaseException) -> bool:
    """Return True when Chroma fails with a stale-HNSW 'Nothing found on disk' error."""
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        if "nothing found on disk" in str(curr).lower():
            return True
        curr = curr.__cause__ or curr.__context__
    return False


class _UnsupportedFilter(Exception):
    """Raised when a Chroma ``where`` clause uses an operator outside the fast path."""


@dataclass(frozen=True, slots=True)
class _DenseSnapshot:
    """Immutable, level-partitioned contiguous float32 cache for one store version."""

    version: int
    total_count: int
    max_level: int
    oversized: bool = False
    dim: int = 0
    ids: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()
    metadatas: tuple[dict[str, Any], ...] = ()
    embs: np.ndarray = field(default_factory=lambda: _EMPTY_EMBS)
    id_to_idx: dict[str, int] | None = None
    level_slices: dict[int, tuple[int, int]] | None = None
    doc_indices: dict[str, np.ndarray] | None = None


#: Process-wide store cache, keyed by (resolved persist path, collection).
#:
#: Opening a Chroma collection costs ~6 ms, and the query path was paying that on
#: *every* ``retrieve()`` and ``index_document()`` call — roughly a quarter of a
#: warm query's total latency spent reconnecting to a local database. A store is
#: stateless apart from its client and collection handle, so one instance per
#: (path, collection) is reused instead.
_SHARED_STORES: dict[tuple[str, str], ChromaVectorStore] = {}
_SHARED_LOCK = threading.Lock()
#: Monotonic mutation counter per resolved (persist_path, collection_name) so
#: downstream read caches (such as retrieval's hybrid index) invalidate safely
#: even when writes occur through a non-shared store instance.
_STORE_VERSIONS: dict[tuple[str, str], int] = {}
#: Immutable level-partitioned dense snapshots keyed like ``_SHARED_STORES``.
_DENSE_CACHES: dict[tuple[str, str], _DenseSnapshot] = {}
#: Per-version mutated document_ids so HybridIndex updates incrementally.
_DIRTY_DOC_LOG: dict[tuple[str, str], list[tuple[int, frozenset[str]]]] = {}
#: Latest version that requires a full rebuild (e.g. reset_shared_cache).
_FULL_RESET_VERSIONS: dict[tuple[str, str], int] = {}
_MAX_DIRTY_LOG_ENTRIES = 256


def _store_key(persist_path: str | Path, collection_name: str) -> tuple[str, str]:
    return (str(Path(persist_path).resolve()), str(collection_name))


def _bump_store_version(
    persist_path: Path,
    collection_name: str,
    *,
    document_ids: Sequence[str] | set[str] | None = None,
) -> None:
    key = _store_key(persist_path, collection_name)
    with _SHARED_LOCK:
        new_ver = _STORE_VERSIONS.get(key, 0) + 1
        _STORE_VERSIONS[key] = new_ver
        _DENSE_CACHES.pop(key, None)
        if document_ids is None:
            _DIRTY_DOC_LOG.pop(key, None)
            _FULL_RESET_VERSIONS[key] = new_ver
            return
        dirty = frozenset(did for did in document_ids if did)
        log = _DIRTY_DOC_LOG.setdefault(key, [])
        log.append((new_ver, dirty))
        if len(log) > _MAX_DIRTY_LOG_ENTRIES:
            del log[:-_MAX_DIRTY_LOG_ENTRIES]


def store_version(persist_path: str | Path, collection_name: str) -> int:
    """Return the current write version for ``(persist_path, collection_name)``."""
    key = _store_key(persist_path, collection_name)
    with _SHARED_LOCK:
        return _STORE_VERSIONS.get(key, 0)


def dirty_documents_since(
    persist_path: str | Path,
    collection_name: str,
    since_version: int,
) -> set[str] | None:
    """Return ``document_id``s mutated after *since_version*, or ``None`` for full rebuild."""
    key = _store_key(persist_path, collection_name)
    with _SHARED_LOCK:
        current = _STORE_VERSIONS.get(key, 0)
        if current == since_version:
            return set()
        if since_version < _FULL_RESET_VERSIONS.get(key, 0):
            return None
        log = _DIRTY_DOC_LOG.get(key)
        if not log or log[0][0] > since_version + 1:
            return None
        dirty: set[str] = set()
        for ver, docs in log:
            if ver > since_version:
                dirty.update(docs)
        return dirty
    with _SHARED_LOCK:
        return _STORE_VERSIONS.get(key, 0)


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool))


def _meta_eq(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return bool(left == right)


def _normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return _EMPTY_EMBS
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    out = np.ascontiguousarray(arr / norms, dtype=np.float32)
    out.flags.writeable = False
    return out


def _normalize_query(vector: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _match_clause(meta: Mapping[str, Any], clause: Mapping[str, Any]) -> bool:
    for key, cond in clause.items():
        if key == "$and":
            if not (isinstance(cond, Sequence) and not isinstance(cond, (str, bytes))):
                raise _UnsupportedFilter
            for sub in cond:
                if not isinstance(sub, Mapping):
                    raise _UnsupportedFilter
                if not _match_clause(meta, sub):
                    return False
            continue
        if key == "$or":
            if not (isinstance(cond, Sequence) and not isinstance(cond, (str, bytes))):
                raise _UnsupportedFilter
            matched = False
            for sub in cond:
                if not isinstance(sub, Mapping):
                    raise _UnsupportedFilter
                if _match_clause(meta, sub):
                    matched = True
            if not matched:
                return False
            continue
        if key.startswith("$"):
            raise _UnsupportedFilter

        val = meta.get(key)
        if isinstance(cond, Mapping):
            if not cond:
                raise _UnsupportedFilter
            for op, target in cond.items():
                if op == "$eq":
                    if not _is_scalar(target):
                        raise _UnsupportedFilter
                    if val is None or not _meta_eq(val, target):
                        return False
                elif op == "$in":
                    if not (
                        isinstance(target, Sequence)
                        and not isinstance(target, (str, bytes))
                        and all(_is_scalar(t) for t in target)
                    ):
                        raise _UnsupportedFilter
                    if val is None or not any(_meta_eq(val, t) for t in target):
                        return False
                elif op in ("$gt", "$gte", "$lt", "$lte"):
                    if not _is_real_number(target):
                        raise _UnsupportedFilter
                    if not _is_real_number(val):
                        return False
                    if (
                        (op == "$gt" and not (val > target))
                        or (op == "$gte" and not (val >= target))
                        or (op == "$lt" and not (val < target))
                        or (op == "$lte" and not (val <= target))
                    ):
                        return False
                else:
                    raise _UnsupportedFilter
        elif _is_scalar(cond):
            if val is None or not _meta_eq(val, cond):
                return False
        else:
            raise _UnsupportedFilter
    return True


def _validate_supported_filter(clause: Mapping[str, Any]) -> None:
    for key, cond in clause.items():
        if key in ("$and", "$or"):
            if not (isinstance(cond, Sequence) and not isinstance(cond, (str, bytes))):
                raise _UnsupportedFilter
            for sub in cond:
                if not isinstance(sub, Mapping):
                    raise _UnsupportedFilter
                _validate_supported_filter(sub)
        elif key.startswith("$"):
            raise _UnsupportedFilter
        elif isinstance(cond, Mapping):
            if not cond:
                raise _UnsupportedFilter
            for op, target in cond.items():
                if op == "$eq":
                    if not _is_scalar(target):
                        raise _UnsupportedFilter
                elif op == "$in":
                    if not (
                        isinstance(target, Sequence)
                        and not isinstance(target, (str, bytes))
                        and all(_is_scalar(t) for t in target)
                    ):
                        raise _UnsupportedFilter
                elif op in ("$gt", "$gte", "$lt", "$lte"):
                    if not _is_real_number(target):
                        raise _UnsupportedFilter
                else:
                    raise _UnsupportedFilter
        elif not _is_scalar(cond):
            raise _UnsupportedFilter


def _level_slice_or_indices(
    level_slices: dict[int, tuple[int, int]],
    levels: Sequence[Any],
) -> tuple[int, int] | np.ndarray:
    spans: list[tuple[int, int]] = []
    seen: set[int] = set()
    for raw in levels:
        if not _is_strict_int(raw) or raw in seen:
            continue
        seen.add(raw)
        span = level_slices.get(raw)
        if span is not None and span[0] < span[1]:
            spans.append(span)
    if not spans:
        return (0, 0)
    spans.sort()
    min_start = spans[0][0]
    max_end = spans[-1][1]
    if sum(end - start for start, end in spans) == max_end - min_start:
        return (min_start, max_end)
    return np.concatenate([np.arange(start, end, dtype=np.int32) for start, end in spans])


def _extract_seed_candidates(
    snapshot: _DenseSnapshot,
    clause: Mapping[str, Any],
) -> tuple[int, int] | np.ndarray | None:
    """Narrow candidate rows using top-level or ``$and`` level/document_id bounds."""
    level_slices = snapshot.level_slices or {}
    doc_indices = snapshot.doc_indices or {}

    clauses: list[Mapping[str, Any]] = [clause]
    and_items = clause.get("$and")
    if isinstance(and_items, Sequence) and not isinstance(and_items, (str, bytes)):
        clauses.extend(sub for sub in and_items if isinstance(sub, Mapping))

    doc_seed: np.ndarray | None = None
    level_bounds: tuple[int, int] | np.ndarray | None = None

    for item in clauses:
        if "document_id" in item and isinstance(item["document_id"], str):
            cand = doc_indices.get(item["document_id"], _EMPTY_INT32)
            if doc_seed is None or cand.size < doc_seed.size:
                doc_seed = cand
        if "level" in item:
            cond = item["level"]
            bound: tuple[int, int] | np.ndarray | None = None
            if _is_strict_int(cond):
                bound = level_slices.get(cond, (0, 0))
            elif isinstance(cond, Mapping) and len(cond) == 1:
                if "$eq" in cond and _is_strict_int(cond["$eq"]):
                    bound = level_slices.get(cond["$eq"], (0, 0))
                elif (
                    "$in" in cond
                    and isinstance(cond["$in"], Sequence)
                    and not isinstance(cond["$in"], (str, bytes))
                    and all(_is_strict_int(v) for v in cond["$in"])
                ):
                    bound = _level_slice_or_indices(level_slices, cond["$in"])
            if bound is not None and (level_bounds is None):
                level_bounds = bound

    if doc_seed is not None and level_bounds is not None:
        if isinstance(level_bounds, tuple):
            start, end = level_bounds
            return doc_seed[(doc_seed >= start) & (doc_seed < end)]
        return np.intersect1d(doc_seed, level_bounds, assume_unique=True)
    if doc_seed is not None:
        return doc_seed
    return level_bounds


def _select_candidates(
    snapshot: _DenseSnapshot,
    filters: Mapping[str, Any] | None,
) -> tuple[int, int] | np.ndarray | None:
    """Return a slice ``(start, end)``, index array, or ``None`` (Chroma fallback)."""
    if not filters:
        return (0, snapshot.total_count)

    level_slices = snapshot.level_slices or {}
    doc_indices = snapshot.doc_indices or {}

    if len(filters) == 1:
        key, cond = next(iter(filters.items()))
        if key == "level":
            if _is_strict_int(cond):
                return level_slices.get(cond, (0, 0))
            if isinstance(cond, Mapping) and len(cond) == 1:
                if "$eq" in cond and _is_strict_int(cond["$eq"]):
                    return level_slices.get(cond["$eq"], (0, 0))
                if (
                    "$in" in cond
                    and isinstance(cond["$in"], Sequence)
                    and not isinstance(cond["$in"], (str, bytes))
                    and all(_is_strict_int(v) for v in cond["$in"])
                ):
                    return _level_slice_or_indices(level_slices, cond["$in"])
        elif key == "document_id" and isinstance(cond, str):
            return doc_indices.get(cond, _EMPTY_INT32)

    try:
        _validate_supported_filter(filters)
        seed = _extract_seed_candidates(snapshot, filters)
        if seed is None:
            pool: range | np.ndarray = range(snapshot.total_count)
        elif isinstance(seed, tuple):
            pool = range(seed[0], seed[1])
        else:
            pool = seed
        matched = [int(i) for i in pool if _match_clause(snapshot.metadatas[int(i)], filters)]
    except _UnsupportedFilter:
        return None
    if not matched:
        return _EMPTY_INT32
    return np.asarray(matched, dtype=np.int32)


class ChromaVectorStore:
    """Store and search GRAFT tree nodes using precomputed embeddings.

    Records are upserted by ``chunk_id``. Reusing an ID replaces that record,
    which makes rebuilding an index safe and deterministic.
    """

    def __init__(
        self,
        persist_path: str | Path = DEFAULT_PERSIST_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        if not str(collection_name).strip():
            raise ValueError("collection_name must not be empty")

        self.persist_path = Path(persist_path)
        self.collection_name = str(collection_name)
        self._cache_key = _store_key(self.persist_path, self.collection_name)
        self._closed = False
        self._op_lock = threading.RLock()
        self._client = chromadb.PersistentClient(path=str(self.persist_path))
        self._collection = self._open_collection()

    def _open_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _reopen_collection(self) -> None:
        with self._op_lock:
            if self._closed:
                raise RuntimeError("ChromaVectorStore is closed")
            self._collection = self._open_collection()

    def _run_chroma(self, op: Callable[[Any], _T]) -> _T:
        """Serialize Chroma calls and reopen/retry once on stale-HNSW disk errors."""
        with self._op_lock:
            if self._closed:
                raise RuntimeError("ChromaVectorStore is closed")
            try:
                return op(self._collection)
            except Exception as exc:
                if not _is_stale_hnsw_error(exc):
                    raise
                self._reopen_collection()
                return op(self._collection)

    def insert(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        embedding: Sequence[float],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Insert or replace one embedded node and its metadata.

        ``document_id`` is copied into Chroma metadata so query results match
        the Retrieval -> Router contract in ``docs/interfaces.md``.
        """
        record_id, document, vector, record_metadata = self._prepare_record(
            chunk_id, document_id, text, embedding, metadata
        )
        embeddings: list[Sequence[float] | Sequence[int]] = [vector]
        self._run_chroma(
            lambda col: col.upsert(
                ids=[record_id],
                documents=[document],
                embeddings=embeddings,
                metadatas=[record_metadata],
            )
        )
        _bump_store_version(
            self.persist_path,
            self.collection_name,
            document_ids=(str(record_metadata["document_id"]),),
        )

    def insert_many(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Insert or replace many records in a single Chroma round trip.

        Each record is a mapping with ``chunk_id``, ``document_id``, ``text``,
        ``embedding`` and optional ``metadata`` — the same shape
        :meth:`insert` takes.

        Every record is validated *before* anything is written, so a bad record
        anywhere in the batch aborts the whole call with nothing persisted.
        That is stricter than :meth:`insert` in a loop, where earlier records
        would already be committed when a later one failed.
        """
        prepared = [
            self._prepare_record(
                r["chunk_id"],
                r["document_id"],
                r["text"],
                r["embedding"],
                r.get("metadata"),
            )
            for r in records
        ]
        if not prepared:
            return
        embeddings: list[Sequence[float] | Sequence[int]] = [p[2] for p in prepared]
        self._run_chroma(
            lambda col: col.upsert(
                ids=[p[0] for p in prepared],
                documents=[p[1] for p in prepared],
                embeddings=embeddings,
                metadatas=[p[3] for p in prepared],
            )
        )
        _bump_store_version(
            self.persist_path,
            self.collection_name,
            document_ids={str(p[3]["document_id"]) for p in prepared},
        )

    def delete_by_document_id(self, document_id: str) -> None:
        """Delete every stored node belonging to *document_id* and invalidate caches."""
        source_document_id = self._validate_identifier(document_id, "document_id")
        where_clause: Where = cast("Where", {"document_id": source_document_id})
        self._run_chroma(lambda col: col.delete(where=where_clause))
        _bump_store_version(
            self.persist_path,
            self.collection_name,
            document_ids={source_document_id},
        )

    def _prepare_record(
        self,
        chunk_id: str,
        document_id: str,
        text: str,
        embedding: Sequence[float],
        metadata: Mapping[str, Any] | None,
    ) -> tuple[str, str, list[float], dict[str, Any]]:
        """Validate one record and return ``(id, text, vector, metadata)``."""
        record_id = self._validate_identifier(chunk_id, "chunk_id")
        source_document_id = self._validate_identifier(document_id, "document_id")
        vector = self._validate_embedding(embedding)
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        record_metadata = dict(metadata or {})
        supplied_document_id = record_metadata.get("document_id")
        if supplied_document_id is not None and supplied_document_id != source_document_id:
            raise ValueError("metadata document_id must match document_id")
        record_metadata["document_id"] = source_document_id
        return record_id, text, vector, record_metadata

    def _scan_max_level(self) -> int:
        with suppress(Exception):
            got = self._run_chroma(
                lambda col: col.get(
                    where=cast("Where", {"level": {"$gte": 1}}),
                    include=["metadatas"],
                )
            )
            levels: list[int] = []
            for m in got.get("metadatas") or []:
                if m:
                    lvl = m.get("level")
                    if _is_strict_int(lvl):
                        levels.append(lvl)
            if levels:
                return max(levels)
        return 0

    def _build_dense_snapshot(self, version: int) -> _DenseSnapshot | None:
        with self._op_lock:
            total_count = int(self._run_chroma(lambda col: col.count()))
            if total_count == 0:
                return _DenseSnapshot(
                    version=version,
                    total_count=0,
                    max_level=0,
                    id_to_idx={},
                    level_slices={},
                    doc_indices={},
                )
            if total_count > DENSE_CACHE_MAX_NODES:
                return _DenseSnapshot(
                    version=version,
                    total_count=total_count,
                    max_level=self._scan_max_level(),
                    oversized=True,
                )

            res = self._run_chroma(
                lambda col: col.get(include=["documents", "metadatas", "embeddings"])
            )
        raw_ids = res.get("ids") or []
        raw_docs = res.get("documents") or []
        raw_metas = res.get("metadatas") or []
        raw_embs = res.get("embeddings")
        if raw_embs is None or len(raw_embs) != len(raw_ids):
            return None
        if len(raw_ids) != total_count:
            total_count = len(raw_ids)

        level_groups: dict[int | None, list[int]] = {}
        for idx in range(total_count):
            meta = raw_metas[idx] if idx < len(raw_metas) and raw_metas[idx] is not None else {}
            raw_level = meta.get("level")
            lvl = raw_level if _is_strict_int(raw_level) else None
            level_groups.setdefault(lvl, []).append(idx)

        int_levels = sorted(k for k in level_groups if k is not None)
        ordered_orig: list[int] = []
        level_slices: dict[int, tuple[int, int]] = {}
        for lvl in int_levels:
            start = len(ordered_orig)
            ordered_orig.extend(level_groups[lvl])
            level_slices[lvl] = (start, len(ordered_orig))
        if None in level_groups:
            ordered_orig.extend(level_groups[None])

        ordered_ids: list[str] = []
        ordered_docs: list[str] = []
        ordered_metas: list[dict[str, Any]] = []
        ordered_vecs: list[Any] = []
        id_to_idx: dict[str, int] = {}
        doc_groups: dict[str, list[int]] = {}

        for new_idx, orig_idx in enumerate(ordered_orig):
            emb = raw_embs[orig_idx]
            if emb is None:
                return None
            cid = str(raw_ids[orig_idx])
            doc = (
                ""
                if orig_idx >= len(raw_docs) or raw_docs[orig_idx] is None
                else str(raw_docs[orig_idx])
            )
            meta = (
                dict(raw_metas[orig_idx])
                if orig_idx < len(raw_metas) and raw_metas[orig_idx] is not None
                else {}
            )
            ordered_ids.append(cid)
            ordered_docs.append(doc)
            ordered_metas.append(meta)
            ordered_vecs.append(emb)
            id_to_idx[cid] = new_idx
            doc_id = meta.get("document_id")
            if isinstance(doc_id, str):
                doc_groups.setdefault(doc_id, []).append(new_idx)

        embs = _normalize_matrix(np.asarray(ordered_vecs, dtype=np.float32))
        dim = int(embs.shape[1]) if embs.ndim == 2 and total_count > 0 else 0
        doc_indices: dict[str, np.ndarray] = {}
        for doc_id, positions in doc_groups.items():
            arr = np.asarray(positions, dtype=np.int32)
            arr.flags.writeable = False
            doc_indices[doc_id] = arr

        max_lvl = max((lvl for lvl in int_levels if lvl >= 0), default=0)
        return _DenseSnapshot(
            version=version,
            total_count=total_count,
            max_level=max_lvl,
            dim=dim,
            ids=tuple(ordered_ids),
            docs=tuple(ordered_docs),
            metadatas=tuple(ordered_metas),
            embs=embs,
            id_to_idx=id_to_idx,
            level_slices=level_slices,
            doc_indices=doc_indices,
        )

    def _get_dense_snapshot(self) -> _DenseSnapshot | None:
        key = self._cache_key
        with _SHARED_LOCK:
            version = _STORE_VERSIONS.get(key, 0)
            cached = _DENSE_CACHES.get(key)
            if cached is not None and cached.version == version:
                return cached
        snapshot = self._build_dense_snapshot(version)
        if snapshot is None:
            return None
        with _SHARED_LOCK:
            if _STORE_VERSIONS.get(key, 0) == version:
                _DENSE_CACHES[key] = snapshot
        return snapshot

    def max_level(self) -> int:
        """Return the highest integer ``level`` in this collection, cached per version."""
        snapshot = self._get_dense_snapshot()
        if snapshot is not None:
            return snapshot.max_level
        return self._scan_max_level()

    def get_by_ids(
        self,
        ids: Sequence[str],
        *,
        include_embeddings: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch stored records by ``chunk_id`` using the dense cache when available."""
        if not ids:
            return []
        snapshot = self._get_dense_snapshot()
        if snapshot is not None and not snapshot.oversized:
            id_to_idx = snapshot.id_to_idx or {}
            out: list[dict[str, Any]] = []
            for raw_id in ids:
                idx = id_to_idx.get(raw_id)
                if idx is None:
                    continue
                record: dict[str, Any] = {
                    "chunk_id": snapshot.ids[idx],
                    "text": snapshot.docs[idx],
                    "metadata": dict(snapshot.metadatas[idx]),
                }
                if include_embeddings:
                    record["embedding"] = snapshot.embs[idx]
                out.append(record)
            return out

        include: Include = (
            ["documents", "metadatas", "embeddings"]
            if include_embeddings
            else ["documents", "metadatas"]
        )
        res = self._run_chroma(lambda col: col.get(ids=list(ids), include=include))
        raw_ids = res.get("ids") or []
        raw_docs = res.get("documents") or []
        raw_metas = res.get("metadatas") or []
        raw_embs = res.get("embeddings")
        out = []
        for idx, cid in enumerate(raw_ids):
            record = {
                "chunk_id": cid,
                "text": raw_docs[idx] if idx < len(raw_docs) and raw_docs[idx] is not None else "",
                "metadata": dict(raw_metas[idx])
                if idx < len(raw_metas) and raw_metas[idx] is not None
                else {},
            }
            if include_embeddings:
                record["embedding"] = (
                    raw_embs[idx] if raw_embs is not None and idx < len(raw_embs) else None
                )
            out.append(record)
        return out

    def query(
        self,
        embedding: Sequence[float],
        n_results: int = 5,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return nearest nodes, optionally restricted by a Chroma filter."""
        vector = self._validate_embedding(embedding)
        if isinstance(n_results, bool) or not isinstance(n_results, int) or n_results < 1:
            raise ValueError("n_results must be a positive integer")
        if filters is not None and not isinstance(filters, Mapping):
            raise TypeError("filters must be a mapping or None")

        snapshot = self._get_dense_snapshot()
        if snapshot is not None and not snapshot.oversized:
            if snapshot.total_count == 0:
                return []
            if len(vector) == snapshot.dim:
                candidates = _select_candidates(snapshot, filters)
                if candidates is not None:
                    q_vec = _normalize_query(vector)
                    if isinstance(candidates, tuple):
                        start, end = candidates
                        if start >= end:
                            return []
                        scores = snapshot.embs[start:end] @ q_vec
                        row_offset = start
                        row_lookup: np.ndarray | None = None
                    else:
                        if candidates.size == 0:
                            return []
                        scores = snapshot.embs[candidates] @ q_vec
                        row_offset = 0
                        row_lookup = candidates

                    limit = min(n_results, int(scores.shape[0]))
                    if limit == int(scores.shape[0]):
                        order = np.argsort(-scores, kind="stable")
                    else:
                        cand = np.argpartition(-scores, limit - 1)[:limit]
                        order = cand[np.argsort(-scores[cand], kind="stable")]

                    results: list[dict[str, Any]] = []
                    for local_pos in order:
                        pos = int(local_pos)
                        row_idx = row_offset + pos if row_lookup is None else int(row_lookup[pos])
                        numeric_distance = max(0.0, min(2.0, 1.0 - float(scores[pos])))
                        results.append(
                            {
                                "chunk_id": snapshot.ids[row_idx],
                                "text": snapshot.docs[row_idx],
                                "distance": numeric_distance,
                                "score": 1.0 - numeric_distance,
                                "metadata": dict(snapshot.metadatas[row_idx]),
                            }
                        )
                    return results

        query_args: dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if filters:
            query_args["where"] = dict(filters)

        response = self._run_chroma(lambda col: col.query(**query_args))
        ids = response.get("ids", [[]])[0]
        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]

        results = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=False
        ):
            numeric_distance = float(distance)
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": document,
                    "distance": numeric_distance,
                    "score": 1.0 - numeric_distance,
                    "metadata": metadata or {},
                }
            )
        return results

    def get_all_records(self, *, include_embeddings: bool = True) -> dict[str, Any]:
        """Fetch all stored records through the serialized, retry-safe Chroma wrapper."""
        include: Include = (
            ["documents", "metadatas", "embeddings"]
            if include_embeddings
            else ["documents", "metadatas"]
        )
        return dict(self._run_chroma(lambda col: col.get(include=include)))

    def get_records_for_documents(
        self,
        document_ids: Sequence[str] | set[str],
        *,
        include_embeddings: bool = True,
    ) -> dict[str, Any]:
        """Fetch stored records only for *document_ids* through the serialized wrapper."""
        doc_list = sorted({str(did) for did in document_ids if did})
        if not doc_list:
            return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
        include: Include = (
            ["documents", "metadatas", "embeddings"]
            if include_embeddings
            else ["documents", "metadatas"]
        )
        where_clause: Where = cast(
            "Where",
            {"document_id": doc_list[0]}
            if len(doc_list) == 1
            else {"document_id": {"$in": doc_list}},
        )
        return dict(self._run_chroma(lambda col: col.get(where=where_clause, include=include)))

    def list_document_ids(self) -> set[str]:
        """Return distinct ``document_id`` values currently stored in the collection."""
        snapshot = self._get_dense_snapshot()
        if snapshot is not None and not snapshot.oversized:
            return {did for did in (snapshot.doc_indices or {}) if did}
        response = self._run_chroma(lambda col: col.get(include=["metadatas"]))
        metadatas = response.get("metadatas") or []
        return {
            str(meta["document_id"])
            for meta in metadatas
            if isinstance(meta, Mapping) and meta.get("document_id")
        }

    def close(self) -> None:
        """Release ChromaDB resources held by this store instance."""
        with self._op_lock:
            if self._closed:
                return
            self._closed = True
            with suppress(AttributeError):
                del self._collection
            try:
                close_fn = getattr(self._client, "close", None)
                if callable(close_fn):
                    close_fn()
            finally:
                with suppress(AttributeError):
                    del self._client
                # Break internal SQLite/HNSW reference cycles promptly so Windows
                # releases file locks before TemporaryDirectory teardown runs.
                gc.collect()

    @classmethod
    def shared(
        cls,
        persist_path: str | Path = DEFAULT_PERSIST_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> ChromaVectorStore:
        """Return a cached store for ``(persist_path, collection_name)``.

        Prefer this on hot paths. A store handed out here must **not** be
        ``close()``d by the caller — it is shared with every other caller for
        the same key. If it is closed anyway, the next ``shared()`` call drops
        it from the cache and builds a fresh one, so a stray close degrades
        performance rather than causing a fault.

        Chroma's client and collection handles are safe to use concurrently,
        which matters because FastAPI runs these sync endpoints in a threadpool.
        """
        key = _store_key(persist_path, collection_name)
        with _SHARED_LOCK:
            store = _SHARED_STORES.get(key)
            if store is not None and not store._closed:
                return store
            store = cls(persist_path=persist_path, collection_name=collection_name)
            _SHARED_STORES[key] = store
            return store

    @classmethod
    def reset_shared_cache(cls) -> None:
        """Close and drop every cached store. Used by tests for isolation."""
        with _SHARED_LOCK:
            stores = list(_SHARED_STORES.values())
            _SHARED_STORES.clear()
            _DENSE_CACHES.clear()
            _DIRTY_DOC_LOG.clear()
            for key in list(_STORE_VERSIONS):
                new_ver = _STORE_VERSIONS[key] + 1
                _STORE_VERSIONS[key] = new_ver
                _FULL_RESET_VERSIONS[key] = new_ver
        for store in stores:
            # Teardown is best effort: a store that fails to close must not
            # prevent the others from being released.
            with suppress(Exception):
                store.close()

    def __enter__(self) -> ChromaVectorStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @staticmethod
    def _validate_identifier(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        return value

    @staticmethod
    def _validate_embedding(embedding: Sequence[float]) -> list[float]:
        if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence):
            raise TypeError("embedding must be a sequence of numbers")
        if not embedding:
            raise ValueError("embedding must not be empty")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in embedding
        ):
            raise TypeError("embedding must contain only numbers")
        return [float(value) for value in embedding]
