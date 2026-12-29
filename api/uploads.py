"""File upload and SSE chat endpoints for GRAFT."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import settings
from db.logger import (
    create_upload,
    get_upload,
    get_uploads_by_ids,
    init_db,
    update_upload_status,
)

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)
_DEFAULT_MAX_UPLOAD_MB = settings.max_upload_mb
MAX_UPLOAD_MB = _DEFAULT_MAX_UPLOAD_MB
CHAT_FILE_WAIT_TIMEOUT_SECONDS = 60.0


def effective_max_upload_mb() -> int:
    """Return the active upload cap in MB, honouring both settings and monkeypatches."""
    if MAX_UPLOAD_MB != _DEFAULT_MAX_UPLOAD_MB:
        return int(MAX_UPLOAD_MB)
    return int(settings.max_upload_mb)


ALLOWED_EXT = {".pdf", ".docx", ".txt"}
ALLOWED_MIME = {
    "application/pdf",
    "application/x-pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
}
GENERIC_MIME = {"", "application/octet-stream"}


def _upload_dir() -> Path:
    return Path(settings.upload_dir)


def ensure_upload_dir() -> Path:
    """Ensure the configured upload directory exists and is writable."""
    target = _upload_dir()
    try:
        target.mkdir(parents=True, exist_ok=True)
        if not target.is_dir():
            raise NotADirectoryError(f"{target} is not a directory")
        # Probe actual write access so read-only mounts fail at startup, not on first upload.
        with tempfile.NamedTemporaryFile(dir=target, prefix=".graft_write_check_"):
            pass
    except OSError as exc:
        raise RuntimeError(f"Cannot prepare writable upload directory {target}: {exc}") from exc
    return target


def _public_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Strip internal filesystem paths before returning upload metadata to clients."""
    return {
        "id": rec["id"],
        "name": rec["name"],
        "size": rec["size"],
        "status": rec["status"],
        "error": rec.get("error"),
    }


def _get_record(fid: str) -> dict[str, Any] | None:
    init_db()
    return get_upload(fid)


def _set_status(fid: str, status: str, error: str | None = None) -> None:
    init_db()
    update_upload_status(fid, status, error=error)


def _lookup_uploads(upload_ids: list[str]) -> dict[str, dict[str, Any]]:
    init_db()
    return get_uploads_by_ids(upload_ids)


def _create_upload_record(
    upload_id: str,
    name: str,
    size: int,
    path: Path,
) -> dict[str, Any]:
    init_db()
    return create_upload(
        upload_id=upload_id,
        name=name,
        size=size,
        path=path,
        status="uploaded",
    )


def _client_filename(raw_name: str | None, fallback: str) -> str:
    """Strip POSIX and Windows directory prefixes from an uploaded filename."""
    cleaned = re.split(r"[/\\]", (raw_name or "").strip())[-1]
    return cleaned or fallback


def _sniff_ok(head: bytes, ext: str) -> bool:
    if ext == ".pdf":
        return head.startswith(b"%PDF")
    if ext == ".docx":
        return head.startswith(b"PK")  # docx is a zip container
    return b"\x00" not in head  # txt: no NUL bytes


@router.post("/files", status_code=201)
async def upload(bg: BackgroundTasks, file: Annotated[UploadFile, File(...)]):
    ext = Path(file.filename or "").suffix.lower()
    ctype = (file.content_type or "").split(";", 1)[0].strip().lower()
    if ext not in ALLOWED_EXT or (ctype not in ALLOWED_MIME and ctype not in GENERIC_MIME):
        raise HTTPException(415, "Only PDF, DOCX or TXT files are supported")

    fid = uuid.uuid4().hex
    dest = ensure_upload_dir() / f"{fid}{ext}"  # never use the client filename on disk

    limit_mb = effective_max_upload_mb()
    limit = limit_mb * 1024 * 1024
    sniff_limit = 65536
    size, head = 0, bytearray()
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                if len(head) < sniff_limit:
                    head.extend(chunk[: sniff_limit - len(head)])
                size += len(chunk)
                if size > limit:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"File is larger than {limit_mb} MB")
                out.write(chunk)

        if size == 0 or not _sniff_ok(bytes(head), ext):
            dest.unlink(missing_ok=True)
            raise HTTPException(415, "File is empty or its content doesn't match its type")

        safe_name = _client_filename(file.filename, f"{fid}{ext}")
        record = await asyncio.to_thread(_create_upload_record, fid, safe_name, size, dest)
    except HTTPException:
        raise
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    bg.add_task(_process, fid)
    return _public_record(record)


async def _process(fid: str) -> None:
    rec = await asyncio.to_thread(_get_record, fid)
    if rec is None:
        return
    await asyncio.to_thread(_set_status, fid, "parsing", None)
    try:
        from indexing.ingest import parse_document
        from indexing.pipeline import index_document

        file_path = Path(rec["path"])
        ext = file_path.suffix.lower()
        if ext == ".txt":
            text = await asyncio.to_thread(file_path.read_text, encoding="utf-8", errors="replace")
        else:
            # Parse raw text and let index_document chunk it once. Chunking here
            # and again inside index_document duplicated overlap passages and
            # pushed those duplicates to the top of retrieval results.
            text = await asyncio.to_thread(parse_document, file_path)
        await asyncio.to_thread(index_document, text, document_id=fid, source=rec["name"])
        await asyncio.to_thread(_set_status, fid, "ready", None)
    except Exception as exc:
        logger.warning("Background indexing failed for upload %s: %s", fid, exc)
        await asyncio.to_thread(_set_status, fid, "failed", str(exc))


@router.get("/files/{fid}")
def file_status(fid: str):
    rec = _get_record(fid)
    if rec is None:
        raise HTTPException(404, "Unknown file")
    return _public_record(rec)


class ChatReq(BaseModel):
    prompt: str
    file_ids: list[str] = []


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _doc_filters(doc_ids: list[str]) -> dict[str, Any] | None:
    if len(doc_ids) == 1:
        return {"document_id": doc_ids[0]}
    if len(doc_ids) > 1:
        return {"document_id": {"$in": doc_ids}}
    return None


def run_query(prompt: str, doc_ids: list[str]) -> dict[str, Any]:
    from api.query_runner import execute_query

    return execute_query(prompt, filters=_doc_filters(doc_ids))


def run_query_stream(
    prompt: str, doc_ids: list[str], *, llm_client: Any = None
) -> tuple[dict[str, Any], Iterator[str]]:
    from api.query_runner import _UNSET, execute_query_stream

    return execute_query_stream(
        prompt,
        filters=_doc_filters(doc_ids),
        llm_client=_UNSET if llm_client is None else llm_client,
    )


_STREAM_EOF = object()


def _next_token(it: Iterator[str]) -> str | object:
    return next(it, _STREAM_EOF)


@router.post("/chat")
async def chat(req: ChatReq, request: Request):
    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")

    from api.main import _get_cached_llm_client

    llm_client = _get_cached_llm_client(request.app)

    async def events():
        token_iter: Iterator[str] | None = None
        try:
            for fid in req.file_ids:
                deadline = time.monotonic() + CHAT_FILE_WAIT_TIMEOUT_SECONDS
                rec = await asyncio.to_thread(_get_record, fid)
                while rec and rec.get("status") in ("uploaded", "parsing"):
                    if await request.is_disconnected():
                        return
                    if time.monotonic() >= deadline:
                        yield _sse("error", {"message": "Timed out waiting for document indexing"})
                        return
                    status = rec["status"]
                    yield _sse("status", {"file": fid, "status": status, "state": status})
                    await asyncio.sleep(0.25)
                    rec = await asyncio.to_thread(_get_record, fid)
                if not rec or rec.get("status") != "ready":
                    reason = (rec or {}).get("error") or "unknown file"
                    yield _sse("error", {"message": f"Could not process document: {reason}"})
                    return

            from api.query_runner import execute_query_stream

            meta, active_iter = await asyncio.to_thread(
                execute_query_stream,
                req.prompt,
                filters=_doc_filters(req.file_ids),
                llm_client=llm_client,
            )
            token_iter = active_iter
            evidence = meta.get("evidence") or []
            evidence_doc_ids = [
                str(ev.get("document_id") or ev.get("source"))
                for ev in evidence
                if ev.get("document_id") or ev.get("source")
            ]
            lookup_ids = list(dict.fromkeys([*req.file_ids, *evidence_doc_ids]))
            records_by_id = await asyncio.to_thread(_lookup_uploads, lookup_ids)
            for ev in evidence:
                doc_id = ev.get("document_id") or ev.get("source")
                if doc_id:
                    rec = records_by_id.get(doc_id)
                    if rec:
                        ev["source"] = rec["name"]

            yield _sse(
                "meta",
                {
                    "routing": meta.get("routing"),
                    "evidence": evidence,
                    "module_results": meta.get("module_results") or [],
                    "latency_ms": meta.get("latency_ms"),
                },
            )

            while True:
                if await request.is_disconnected():
                    break
                token = await asyncio.to_thread(_next_token, active_iter)
                if token is _STREAM_EOF:
                    break
                if isinstance(token, str) and token:
                    yield _sse("token", {"t": token, "text": token})

            if not await request.is_disconnected():
                yield _sse("done", {})
        except HTTPException as exc:
            yield _sse("error", {"message": str(exc.detail)})
        except Exception:
            logger.exception("Chat stream failed")
            yield _sse("error", {"message": "Something went wrong while processing the chat"})
        finally:
            close_fn = getattr(token_iter, "close", None)
            if callable(close_fn):
                close_fn()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
