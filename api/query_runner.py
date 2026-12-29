"""Shared query execution pipeline for GRAFT."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import HTTPException

import generation
from config import settings
from db.logger import init_db, log_query
from embeddings import embed_text
from generation import synthesize, synthesize_stream
from modules.contradiction_detection import ContradictionDetectionModule
from modules.fact_lookup import FactLookupModule
from modules.multi_hop import MultiHopModule
from modules.numeric_reasoning import NumericReasoningModule
from retrieval import retrieve
from router import route

logger = logging.getLogger(__name__)
_UNSET = object()

MODULE_REGISTRY: dict[str, Any] = {
    "fact_lookup": FactLookupModule(),
    "multi_hop": MultiHopModule(),
    "numeric_reasoning": NumericReasoningModule(),
    "contradiction_detection": ContradictionDetectionModule(),
}


def _embed_query(query: str) -> list[float]:
    return embed_text(query)


def to_evidence_dicts(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for ev in evidence:
        meta = ev.get("metadata") or {}
        doc_id = meta.get("document_id") or ev.get("document_id")
        source = meta.get("source") or ev.get("source") or doc_id
        items.append(
            {
                "source": source,
                "page": meta.get("page") or ev.get("page"),
                "chunk_id": ev.get("chunk_id") or meta.get("chunk_id"),
                "node_id": meta.get("node_id") or ev.get("node_id"),
                "level": meta.get("level")
                if isinstance(meta.get("level"), int)
                else ev.get("level"),
                "score": ev.get("score"),
                "text": (ev.get("text") or "")[:600] if ev.get("text") else None,
                "document_id": doc_id,
            }
        )
    return items


def _resolve_llm_client(llm_client: Any) -> Any | None:
    """Resolve an optional LLM client once without retrying caller-supplied None."""
    if llm_client is not _UNSET:
        return llm_client
    if not getattr(settings, "llm_enabled", False):
        return None
    try:
        return generation.create_llm_client()
    except Exception as exc:
        logger.warning(
            "LLM client creation failed (%s: %s); using fallback.",
            type(exc).__name__,
            exc,
        )
        return None


def _prepare_query(
    query_text: str,
    request_id: str | None = None,
    retrieval_depth_override: int | None = None,
    filters: dict[str, Any] | None = None,
) -> tuple[str, float, Any, list[dict[str, Any]], list[Any]]:
    """Run routing, retrieval, and activated specialist modules."""
    if not query_text or not query_text.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    req_id = request_id or f"req_{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()

    from generation import get_tier_budget

    decision = route(query_text, retrieval_depth_override=retrieval_depth_override)
    tier_budget = get_tier_budget(decision.complexity)
    n_results = tier_budget.n_results if tier_budget is not None else 5

    q_emb = _embed_query(query_text)
    try:
        retrieved = retrieve(
            q_emb,
            n_results=n_results,
            retrieval_depth=decision.retrieval_depth,
            filters=filters,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"retrieval failed: {exc}") from exc

    module_results = []
    for name in decision.activated_modules:
        mod = MODULE_REGISTRY.get(name)
        if mod is None:
            continue
        try:
            module_results.append(mod(req_id, query_text, retrieved))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"module {name} failed: {exc}") from exc

    return req_id, t0, decision, retrieved, module_results


def _log_graft_query(req_id: str, query_text: str, decision: Any, latency_ms: float) -> None:
    try:
        init_db()
        log_query(
            query_text=query_text,
            system="graft",
            latency_ms=latency_ms,
            modules_fired=decision.activated_modules,
            retrieval_depth=str(decision.retrieval_depth),
        )
    except Exception as exc:
        logger.warning(
            "Query logging failed for request %s: %s: %s", req_id, type(exc).__name__, exc
        )


def execute_query(
    query_text: str,
    request_id: str | None = None,
    retrieval_depth_override: int | None = None,
    filters: dict[str, Any] | None = None,
    llm_client: Any = _UNSET,
) -> dict[str, Any]:
    """Execute the full GRAFT pipeline: route -> retrieve -> modules -> synthesize -> log."""
    req_id, t0, decision, retrieved, module_results = _prepare_query(
        query_text,
        request_id=request_id,
        retrieval_depth_override=retrieval_depth_override,
        filters=filters,
    )

    try:
        active_llm = _resolve_llm_client(llm_client)
        if active_llm is not None:
            final = synthesize(
                req_id,
                query_text,
                retrieved,
                module_results,
                llm_client=active_llm,
                complexity=decision.complexity,
            )
        else:
            final = synthesize(req_id, query_text, retrieved, module_results)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generation failed: {exc}") from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    _log_graft_query(req_id, query_text, decision, latency_ms)

    evidence_raw = final.get("evidence") or retrieved
    module_results_dicts = [
        m.to_dict() if hasattr(m, "to_dict") else dict(m) for m in module_results
    ]
    return {
        "request_id": req_id,
        "answer": str(final.get("answer", "")),
        "evidence": to_evidence_dicts(evidence_raw),
        "routing": decision.to_dict(),
        "module_results": module_results_dicts,
        "latency_ms": round(latency_ms, 2),
    }


def execute_query_stream(
    query_text: str,
    request_id: str | None = None,
    retrieval_depth_override: int | None = None,
    filters: dict[str, Any] | None = None,
    llm_client: Any = _UNSET,
) -> tuple[dict[str, Any], Iterator[str]]:
    """Run route -> retrieve -> modules and return ``(meta, token_iterator)``."""
    req_id, t0, decision, retrieved, module_results = _prepare_query(
        query_text,
        request_id=request_id,
        retrieval_depth_override=retrieval_depth_override,
        filters=filters,
    )

    try:
        active_llm = _resolve_llm_client(llm_client)
        evidence_raw, token_iter = synthesize_stream(
            req_id,
            query_text,
            retrieved,
            module_results,
            llm_client=active_llm,
            complexity=decision.complexity if active_llm is not None else None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generation failed: {exc}") from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    _log_graft_query(req_id, query_text, decision, latency_ms)

    module_results_dicts = [
        m.to_dict() if hasattr(m, "to_dict") else dict(m) for m in module_results
    ]
    meta = {
        "request_id": req_id,
        "evidence": to_evidence_dicts(evidence_raw or retrieved),
        "routing": decision.to_dict(),
        "module_results": module_results_dicts,
        "latency_ms": round(latency_ms, 2),
    }
    return meta, token_iter
