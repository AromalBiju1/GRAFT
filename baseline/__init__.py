"""Baselines — true flat leaf RAG, flat hybrid RAG, and legacy all-modules ablation."""

from __future__ import annotations

import inspect
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from embeddings import leaf_collection_name
from generation import synthesize
from indexing.pipeline import ensure_leaf_collection
from modules.base import ModuleResult
from modules.contradiction_detection import ContradictionDetectionModule
from modules.fact_lookup import FactLookupModule
from modules.multi_hop import MultiHopModule
from modules.numeric_reasoning import NumericReasoningModule
from retrieval import retrieve

_DEFAULT_RETRIEVE = retrieve
RetrieverFn = Callable[..., list[dict[str, Any]]]
_TOKEN_RE = re.compile(r"\w+")


def _call_retriever(
    retriever_fn: RetrieverFn,
    query_embedding: list[float],
    *,
    n_results: int,
    filters: dict[str, Any] | None = None,
    collection_name: str | None = None,
    persist_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Invoke *retriever_fn* forwarding collection/path kwargs only when supported."""
    kwargs: dict[str, Any] = {"n_results": n_results, "filters": filters}
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(retriever_fn).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = False

    if collection_name is not None and (accepts_var_kw or "collection_name" in params):
        kwargs["collection_name"] = collection_name
    if persist_path is not None and (accepts_var_kw or "persist_path" in params):
        kwargs["persist_path"] = persist_path
    return retriever_fn(query_embedding, **kwargs)


def _is_summary_node(hit: dict[str, Any]) -> bool:
    meta = hit.get("metadata") or {}
    if meta.get("node_type") == "summary":
        return True
    level = meta.get("level")
    return level is not None and int(level) > 0


def _bm25_scores(query: str, docs: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Lightweight Okapi BM25 scorer over candidate leaf texts."""
    if not docs:
        return []
    q_tokens = _TOKEN_RE.findall(query.lower())
    doc_tokens = [_TOKEN_RE.findall(d.lower()) for d in docs]
    n_docs = len(doc_tokens)
    avgdl = sum(len(t) for t in doc_tokens) / max(n_docs, 1)

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))

    scores: list[float] = []
    for tokens in doc_tokens:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            freq = tf[term]
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-9)))
            score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-9)
        scores.append(score)
    return scores


def run_flat_rag_leaf(
    request_id: str,
    query: str,
    query_embedding: list[float],
    *,
    n_results: int = 5,
    filters: dict[str, Any] | None = None,
    retriever: RetrieverFn | None = None,
    collection_name: str | None = None,
    persist_path: Path | str | None = None,
    llm_client: Any = None,
    max_context_chunks: int | None = None,
) -> dict[str, Any]:
    """Standard flat dense RAG on a leaves-only collection (0 specialist modules)."""
    target_collection = collection_name
    if retriever is None and target_collection is None and retrieve is _DEFAULT_RETRIEVE:
        target_collection = ensure_leaf_collection(persist_path=persist_path)

    retriever_fn = retriever or retrieve
    retrieved = _call_retriever(
        retriever_fn,
        query_embedding,
        n_results=n_results,
        filters=filters,
        collection_name=target_collection,
        persist_path=persist_path,
    )
    # Guard against injected test retrievers that return mixed tree nodes.
    retrieved = [hit for hit in retrieved if not _is_summary_node(hit)][:n_results]

    module_results: list[ModuleResult] = []
    chunk_budget = max_context_chunks if max_context_chunks is not None else n_results
    synth_kwargs: dict[str, Any] = {"max_context_chunks": chunk_budget}
    if llm_client is not None:
        synth_kwargs["llm_client"] = llm_client
    final = synthesize(request_id, query, retrieved, module_results, **synth_kwargs)
    final["module_results"] = []
    final["retrieval"] = retrieved
    final["mode"] = "flat_rag_leaf" if n_results == 5 else f"flat_rag_leaf_k{n_results}"
    return final


def run_flat_hybrid(
    request_id: str,
    query: str,
    query_embedding: list[float],
    *,
    n_results: int = 5,
    candidate_pool: int = 20,
    rrf_k: int = 60,
    filters: dict[str, Any] | None = None,
    retriever: RetrieverFn | None = None,
    collection_name: str | None = None,
    persist_path: Path | str | None = None,
    llm_client: Any = None,
    max_context_chunks: int | None = None,
) -> dict[str, Any]:
    """Flat hybrid (dense + BM25 RRF) RAG over leaves only (0 specialist modules)."""
    target_collection = collection_name
    if retriever is None and target_collection is None and retrieve is _DEFAULT_RETRIEVE:
        target_collection = ensure_leaf_collection(persist_path=persist_path)

    retriever_fn = retriever or retrieve
    pool_size = max(n_results, candidate_pool)
    dense_hits = _call_retriever(
        retriever_fn,
        query_embedding,
        n_results=pool_size,
        filters=filters,
        collection_name=target_collection,
        persist_path=persist_path,
    )
    dense_hits = [hit for hit in dense_hits if not _is_summary_node(hit)]

    bm25_vals = _bm25_scores(query, [str(h.get("text") or "") for h in dense_hits])
    bm25_order = sorted(range(len(dense_hits)), key=lambda i: bm25_vals[i], reverse=True)
    bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

    fused: list[tuple[float, dict[str, Any]]] = []
    for dense_rank, hit in enumerate(dense_hits, start=1):
        idx = dense_rank - 1
        rrf_score = (1.0 / (rrf_k + dense_rank)) + (1.0 / (rrf_k + bm25_rank[idx]))
        item = dict(hit)
        item["rrf_score"] = round(rrf_score, 6)
        fused.append((rrf_score, item))

    fused.sort(key=lambda pair: pair[0], reverse=True)
    retrieved = [item for _, item in fused[:n_results]]

    module_results: list[ModuleResult] = []
    chunk_budget = max_context_chunks if max_context_chunks is not None else n_results
    synth_kwargs: dict[str, Any] = {"max_context_chunks": chunk_budget}
    if llm_client is not None:
        synth_kwargs["llm_client"] = llm_client
    final = synthesize(request_id, query, retrieved, module_results, **synth_kwargs)
    final["module_results"] = []
    final["retrieval"] = retrieved
    final["mode"] = "flat_hybrid"
    return final


def run_baseline_all_modules(
    request_id: str,
    query: str,
    query_embedding: list[float],
    *,
    n_results: int = 8,
    filters: dict[str, Any] | None = None,
    retriever: RetrieverFn | None = None,
    collection_name: str | None = None,
    persist_path: Path | str | None = None,
    llm_client: Any = None,
    max_context_chunks: int | None = None,
) -> dict[str, Any]:
    """Legacy 4-module ablation baseline (not standard RAG)."""
    retriever_fn = retriever or retrieve
    retrieved = _call_retriever(
        retriever_fn,
        query_embedding,
        n_results=n_results,
        filters=filters,
        collection_name=collection_name,
        persist_path=persist_path,
    )

    modules = [
        FactLookupModule(),
        MultiHopModule(),
        NumericReasoningModule(),
        ContradictionDetectionModule(),
    ]
    module_results: list[ModuleResult] = [m(request_id, query, retrieved) for m in modules]
    chunk_budget = max_context_chunks if max_context_chunks is not None else n_results
    synth_kwargs: dict[str, Any] = {"max_context_chunks": chunk_budget}
    if llm_client is not None:
        synth_kwargs["llm_client"] = llm_client
    final = synthesize(request_id, query, retrieved, module_results, **synth_kwargs)
    final["module_results"] = [r.to_dict() for r in module_results]
    final["retrieval"] = retrieved
    final["mode"] = "baseline_all_modules"
    return final


# Backward-compatible export for callers/ablation setups.
run_baseline = run_baseline_all_modules

__all__ = [
    "leaf_collection_name",
    "run_baseline",
    "run_baseline_all_modules",
    "run_flat_hybrid",
    "run_flat_rag_leaf",
]
