"""FastAPI entrypoint — the 'tail' of the project.

Provides:
  GET  /health          liveness + version
  POST /query           gated GRAFT pipeline
  POST /index           ingest raw text into the tree + vector store
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import generation
from api.document_id import _sanitize_document_id, _unique_document_id
from api.query_runner import MODULE_REGISTRY, execute_query, to_evidence_dicts
from api.routes.analytics import router as analytics_router
from api.routes.indexing import _build_levels_dict
from api.schemas import EvidenceItem, HealthResponse, QueryRequest, QueryResponse
from api.uploads import _sniff_ok, effective_max_upload_mb, ensure_upload_dir
from api.uploads import router as uploads_router
from config import settings
from db.logger import init_db, mark_stale_uploads_failed
from embeddings import active_provider, collection_name, embed_text, embedding_dim
from indexing.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_CLUSTER_SIZE,
)
from indexing.pipeline import (
    build_tree,
    existing_document_ids,
    index_document,
    persist_tree_nodes,
    verify_tree_invariants,
)
from logging_config import configure_logging
from vector_store import ChromaVectorStore
from version import __version__

logger = logging.getLogger(__name__)


_LLM_RETRY_BACKOFF_SECONDS = 30.0


def _llm_config_key() -> tuple[Any, ...]:
    return (
        bool(getattr(settings, "llm_enabled", False)),
        getattr(settings, "llm_provider", None),
        getattr(settings, "gemini_model", None),
        getattr(settings, "openai_model", None),
        getattr(settings, "groq_model", None),
        getattr(settings, "ollama_model", None),
        getattr(settings, "llamacpp_model", None),
    )


def _is_llm_configured() -> bool:
    """Lightweight config-only readiness check; never imports or initializes SDKs."""
    if not getattr(settings, "llm_enabled", False):
        return False
    provider = str(getattr(settings, "llm_provider", "") or "").strip().lower()
    if provider in {"llama.cpp", "llama-cpp", "llama_cpp"}:
        provider = "llamacpp"
    if provider == "gemini":
        return bool(str(getattr(settings, "gemini_api_key", "") or "").strip())
    if provider == "openai":
        return bool(str(getattr(settings, "openai_api_key", "") or "").strip())
    if provider == "groq":
        return bool(str(getattr(settings, "groq_api_key", "") or "").strip())
    if provider in {"ollama", "llamacpp"}:
        base_url = str(getattr(settings, f"{provider}_base_url", "") or "").strip()
        model = str(getattr(settings, f"{provider}_model", "") or "").strip()
        return bool(base_url and model)
    return False


def _build_llm_client() -> Any | None:
    """Build an optional LLM client, falling back to None on any failure."""
    if not getattr(settings, "llm_enabled", False):
        return None
    try:
        return generation.create_llm_client()
    except Exception as exc:  # missing provider/key/sdk -> deterministic fallback
        logger.warning(
            "LLM client unavailable (%s: %s); using deterministic fallback.",
            type(exc).__name__,
            exc,
        )
        return None


def _init_llm_state(target_app: FastAPI) -> Any | None:
    """Build and cache the LLM client + readiness metadata on ``app.state``."""
    client = _build_llm_client()
    target_app.state.llm_client = client
    target_app.state.llm_initialized = True
    target_app.state.llm_ready = client is not None
    target_app.state.llm_provider = (
        (getattr(settings, "llm_provider", None) or None) if client is not None else None
    )
    target_app.state.llm_config_key = _llm_config_key()
    target_app.state.llm_last_attempt_at = time.monotonic()
    return client


def _get_cached_llm_client(target_app: FastAPI) -> Any | None:
    """Return cached LLM client on ``app.state``, retrying failed init only after backoff."""
    if not getattr(settings, "llm_enabled", False):
        return None
    cfg_key = _llm_config_key()
    if (
        getattr(target_app.state, "llm_initialized", False)
        and getattr(target_app.state, "llm_config_key", None) == cfg_key
    ):
        cached = getattr(target_app.state, "llm_client", None)
        if cached is not None:
            return cached
        last_try = float(getattr(target_app.state, "llm_last_attempt_at", 0.0))
        if time.monotonic() - last_try < _LLM_RETRY_BACKOFF_SECONDS:
            return None
    return _init_llm_state(target_app)


#: Upload chunking uses the central indexing defaults so /index (multipart),
#: /index (JSON), /api/files, and scripts/index_sample_corpus.py stay identical.
UPLOAD_CHUNK_SIZE_TOKENS = DEFAULT_CHUNK_SIZE
UPLOAD_CHUNK_OVERLAP_TOKENS = DEFAULT_CHUNK_OVERLAP
UPLOAD_CLUSTER_SIZE = DEFAULT_MIN_CLUSTER_SIZE


def _parse_replace_flag(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return False


# MODULE_REGISTRY is re-exported from api.query_runner for backwards compatibility
__all__ = ["MODULE_REGISTRY", "app"]


def _warmup() -> None:
    """Load the embedder and open the Chroma collection before serving traffic.

    Loading ``all-MiniLM-L6-v2`` and creating the collection costs roughly
    0.4 s warm and up to ~17 s on a cold model cache. Left lazy, that lands
    entirely on whichever unlucky request arrives first, which makes the first
    query look like a latency regression rather than a cold start.
    """
    started = time.perf_counter()
    try:
        warmup_embedding = embed_text("warmup")
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path, collection_name=collection_name()
        )
        _ = store.query(warmup_embedding, 1, {"level": 0})
        if getattr(settings, "warmup_nli", False):
            from modules.contradiction_detection import warmup_nli

            nli_t0 = time.perf_counter()
            nli_ok = warmup_nli()
            nli_ms = round((time.perf_counter() - nli_t0) * 1000.0, 2)
            app.state.nli_warmed = nli_ok
            app.state.nli_warmup_ms = nli_ms
            logger.info("NLI warmup done in %.0f ms (warmed=%s)", nli_ms, nli_ok)
        else:
            app.state.nli_warmed = False
            app.state.nli_warmup_ms = None
    except Exception as exc:  # pragma: no cover - startup must not hard-fail
        logger.warning("Warmup failed (%s: %s); serving anyway.", type(exc).__name__, exc)
    else:
        logger.info(
            "Warmup done in %.0f ms (embedder=%s dim=%d)",
            (time.perf_counter() - started) * 1000.0,
            active_provider(),
            embedding_dim(),
        )


@asynccontextmanager
async def lifespan(target_app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    ensure_upload_dir()
    init_db()
    mark_stale_uploads_failed()
    if settings.warmup_on_startup:
        _warmup()
    _init_llm_state(target_app)
    yield
    llm_client = getattr(target_app.state, "llm_client", None)
    close_fn = getattr(llm_client, "close", None)
    if callable(close_fn):
        close_fn()
    target_app.state.llm_client = None
    target_app.state.llm_initialized = False
    target_app.state.llm_ready = False
    generation.close_http_client()
    # Release the cached Chroma handle so the process can exit cleanly and
    # tests do not leak one open client per temporary directory.
    ChromaVectorStore.reset_shared_cache()


app = FastAPI(
    title="GRAFT API",
    version=__version__,
    description="Gated Retrieval Activation Framework for Trees — adaptive RAG",
    lifespan=lifespan,
)


def _cors_origins() -> list[str]:
    """Parse ``CORS_ORIGINS`` into a browser-usable origin list.

    Accepts a comma-separated list and trims whitespace, so every one of
    ``ORIGIN_A,ORIGIN_B``, ``ORIGIN_A, ORIGIN_B`` and a single origin works.
    An empty value (or any item ``*``) becomes ``["*"]`` to preserve the
    dev/demo allow-all behaviour without any extra env var needed -- a
    wildcard mixed into an otherwise-explicit list is treated as allow-all,
    never as an extra allowed origin.
    """
    raw = (settings.cors_origins or "").strip()
    if not raw or raw == "*":
        return ["*"]
    items = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if "*" in items:
        return ["*"]
    return items


def _cors_config() -> tuple[list[str], bool]:
    """Return ``(allowed_origins, allow_credentials)`` for the CORS middleware.

    Per the CORS spec an ``Access-Control-Allow-Origin: *`` response cannot be
    combined with credentialed requests (browsers reject the pair), so wildcard
    mode forces credentials off. Explicit origin lists keep credentials allowed.
    """
    origins = _cors_origins()
    return origins, origins != ["*"]


_cors_allowed_origins, _cors_allow_credentials = _cors_config()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allowed_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _embed_query_stub(query: str) -> list[float]:
    """Embed a query with the same embedder the index used.

    Named for backwards compatibility; it is no longer necessarily a stub. It
    delegates to :func:`embeddings.embed_text`, which falls back to the
    deterministic hash embedding when the real model is unavailable, so
    indexing and querying can never disagree on vector dimensionality.
    """
    return embed_text(query)


def _to_evidence_items(evidence: list[dict[str, Any]]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for ev in to_evidence_dicts(evidence):
        items.append(
            EvidenceItem(
                source=ev.get("source"),
                page=ev.get("page"),
                chunk_id=ev.get("chunk_id"),
                node_id=ev.get("node_id"),
                level=ev.get("level"),
                score=ev.get("score"),
                text=ev.get("text"),
            )
        )
    return items


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    if not getattr(settings, "llm_enabled", False):
        llm_in_use = False
        llm_provider = None
    elif (
        getattr(request.app.state, "llm_initialized", False)
        and getattr(request.app.state, "llm_config_key", None) == _llm_config_key()
    ):
        llm_in_use = bool(getattr(request.app.state, "llm_ready", False))
        llm_provider = getattr(request.app.state, "llm_provider", None) if llm_in_use else None
    else:
        llm_in_use = _is_llm_configured()
        llm_provider = (getattr(settings, "llm_provider", None) or None) if llm_in_use else None
    return HealthResponse(
        status="ok",
        version=__version__,
        chroma_path=str(settings.chroma_path),
        collection=collection_name(),
        embedding_provider=active_provider(),
        embedding_dim=embedding_dim(),
        llm_enabled=llm_in_use,
        llm_in_use=llm_in_use,
        llm_active=llm_in_use,
        llm_available=llm_in_use,
        llm_used=llm_in_use,
        llm_provider=llm_provider,
        max_upload_mb=effective_max_upload_mb(),
        nli_warmed=bool(getattr(request.app.state, "nli_warmed", False)),
        nli_warmup_ms=getattr(request.app.state, "nli_warmup_ms", None),
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request) -> QueryResponse:
    llm_client = _get_cached_llm_client(request.app)
    res = execute_query(
        query_text=req.query,
        request_id=req.request_id,
        retrieval_depth_override=req.retrieval_depth,
        filters=req.filters,
        llm_client=llm_client,
    )
    return QueryResponse(
        request_id=res["request_id"],
        answer=res["answer"],
        evidence=_to_evidence_items(res["evidence"]),
        routing=res["routing"],
        module_results=res.get("module_results", []),
        latency_ms=res["latency_ms"],
    )


@app.post("/index")
async def index_document_endpoint(request: Request) -> dict[str, Any]:
    """Ingest raw text or uploaded files into the tree + vector store.

    Supports two content types:
    - application/json: {"text": "...", "document_id": "doc_123", "source": "optional.pdf"}
    - multipart/form-data: one or more .pdf/.docx files (fields: files, file)

    Both branches now run the *same* pipeline -- parse, token-based chunk,
    embed, cluster, summarise, persist -- via :func:`indexing.pipeline`.
    They previously used different tree builders, which meant a PDF upload and
    a JSON POST produced structurally different trees in the same collection.
    """
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" in content_type:
        # --- Multipart branch: file uploads ---
        form = await request.form()
        upload_files: list[UploadFile] = []

        # Robust detection: starlette stores files as UploadFile-like objects;
        # fastapi.UploadFile may not be identical to starlette's, so use duck typing.
        def _is_file_like(obj: object) -> bool:
            return (
                hasattr(obj, "filename")
                and hasattr(obj, "read")
                and bool(getattr(obj, "filename", None))
            )

        seen: set[int] = set()
        for _, value in form.multi_items():
            if _is_file_like(value) and id(value) not in seen:
                upload_files.append(value)  # type: ignore[arg-type]
                seen.add(id(value))
        # Also check getlist for each known field name to ensure multi-file uploads are captured
        for key in ("files", "file"):
            try:
                items = form.getlist(key)  # type: ignore[attr-defined]
            except Exception:
                items = []
            for item in items:
                if _is_file_like(item) and id(item) not in seen:
                    upload_files.append(item)  # type: ignore[arg-type]
                    seen.add(id(item))

        if not upload_files:
            raise HTTPException(status_code=422, detail="At least one file must be uploaded")

        # Validate extensions
        allowed = {".pdf", ".docx"}
        for uf in upload_files:
            ext = Path(uf.filename or "").suffix.lower()
            if ext not in allowed:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported file type '{ext or '<none>'}'; "
                        "only .pdf and .docx are supported"
                    ),
                )

        # Lazy import to avoid circular deps at startup
        import tempfile

        from indexing.ingest import parse_document

        all_nodes: list[Any] = []
        document_ids: list[str] = []
        replace = _parse_replace_flag(request.query_params.get("replace")) or _parse_replace_flag(
            form.get("replace")
        )
        taken = existing_document_ids()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for uf in upload_files:
                assert uf.filename is not None
                sanitized = _sanitize_document_id(uf.filename)
                doc_id = sanitized if replace else _unique_document_id(sanitized, taken)
                taken.add(doc_id)
                document_ids.append(doc_id)

                ext = Path(uf.filename).suffix.lower()
                tmp_file = tmp_path / f"{doc_id}{ext}"
                limit_mb = effective_max_upload_mb()
                limit_bytes = limit_mb * 1024 * 1024
                size = 0
                head = bytearray()
                with tmp_file.open("wb") as out:
                    while chunk := await uf.read(1024 * 1024):
                        if len(head) < 65536:
                            head.extend(chunk[: 65536 - len(head)])
                        size += len(chunk)
                        if size > limit_bytes:
                            out.close()
                            tmp_file.unlink(missing_ok=True)
                            raise HTTPException(
                                status_code=413,
                                detail=f"File {uf.filename} is larger than {limit_mb} MB",
                            )
                        out.write(chunk)
                if size == 0:
                    raise HTTPException(status_code=422, detail=f"File {uf.filename} is empty")
                if not _sniff_ok(bytes(head), ext):
                    raise HTTPException(
                        status_code=415,
                        detail=f"File {uf.filename} content does not match its extension",
                    )

                try:
                    text = parse_document(tmp_file)
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                except Exception as exc:
                    raise HTTPException(
                        status_code=500, detail=f"Failed to parse {uf.filename}: {exc}"
                    ) from exc

                if not text or not text.strip():
                    raise HTTPException(
                        status_code=422, detail=f"No extractable text in {uf.filename}"
                    )

                nodes = build_tree(
                    text,
                    document_id=doc_id,
                    source=uf.filename,
                    chunk_size=UPLOAD_CHUNK_SIZE_TOKENS,
                    chunk_overlap=UPLOAD_CHUNK_OVERLAP_TOKENS,
                    cluster_size=UPLOAD_CLUSTER_SIZE,
                    embedding_fn=embed_text,
                )
                if not nodes:
                    raise HTTPException(
                        status_code=422, detail=f"No chunks generated for {uf.filename}"
                    )
                verify_tree_invariants(nodes)
                all_nodes.extend(nodes)

            if not all_nodes:
                raise HTTPException(
                    status_code=422, detail="No nodes generated from uploaded files"
                )

            persist_tree_nodes(all_nodes, replace=replace)

        total_chunks = sum(1 for n in all_nodes if n.level == 0)
        return {
            "status": "success",
            "document_ids": document_ids,
            "total_chunks": total_chunks,
            "tree_stats": {
                "total_nodes": len(all_nodes),
                "levels": _build_levels_dict(all_nodes),
            },
        }

    # --- JSON branch: legacy behavior ---
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON payload") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="JSON payload must be an object")

    raw_text = payload.get("text")
    document_id = payload.get("document_id")
    source = payload.get("source")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise HTTPException(status_code=422, detail="text must be a non-empty string")
    if not isinstance(document_id, str) or not document_id.strip():
        raise HTTPException(status_code=422, detail="document_id must be a non-empty string")

    replace = _parse_replace_flag(request.query_params.get("replace")) or _parse_replace_flag(
        payload.get("replace")
    )
    sanitized_doc_id = _sanitize_document_id(document_id)
    safe_doc_id = (
        sanitized_doc_id
        if replace
        else _unique_document_id(
            sanitized_doc_id,
            existing_document_ids(),
        )
    )

    nodes = index_document(raw_text, document_id=safe_doc_id, source=source, replace=replace)
    return {
        "document_id": safe_doc_id,
        "nodes_indexed": len(nodes),
        "nodes": [n.to_dict() for n in nodes[:20]],
    }


app.include_router(uploads_router)
app.include_router(analytics_router)


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
