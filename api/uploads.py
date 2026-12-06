import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

router = APIRouter(prefix="/api")
FILES: dict[str, dict] = {}  # in-memory for now; persist later via db/logger.py
logger = logging.getLogger(__name__)
UPLOAD_DIR = Path("data/uploads")
MAX_UPLOAD_MB = 10
ALLOWED_EXT = {".pdf", ".docx", ".txt"}
ALLOWED_MIME = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
}


def _sniff_ok(head: bytes, ext: str) -> bool:
    if ext == ".pdf":
        return head.startswith(b"%PDF")
    if ext == ".docx":
        return head.startswith(b"PK")  # docx is a zip container
    return b"\x00" not in head  # txt: no NUL bytes


@router.post("/files", status_code=201)
async def upload(bg: BackgroundTasks, file: Annotated[UploadFile, File(...)]):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT or file.content_type not in ALLOWED_MIME:
        raise HTTPException(415, "Only PDF, DOCX or TXT files are supported")

    fid = uuid.uuid4().hex
    dest = UPLOAD_DIR / f"{fid}{ext}"  # never use the client filename on disk
    dest.parent.mkdir(parents=True, exist_ok=True)

    limit = MAX_UPLOAD_MB * 1024 * 1024
    size, head = 0, b""
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            if not head:
                head = chunk[:8]
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB")
            out.write(chunk)

    if size == 0 or not _sniff_ok(head, ext):
        dest.unlink(missing_ok=True)
        raise HTTPException(415, "File is empty or its content doesn't match its type")

    FILES[fid] = {
        "id": fid,
        "name": Path(file.filename).name,
        "size": size,
        "path": str(dest),
        "status": "uploaded",
        "error": None,
    }
    bg.add_task(_process, fid)
    return FILES[fid]


async def _process(fid: str):
    rec = FILES[fid]
    rec["status"] = "parsing"
    try:
        from indexing.ingest import parse_document
        from indexing.pipeline import index_document

        ext = Path(rec["path"]).suffix.lower()
        if ext == ".txt":
            text = Path(rec["path"]).read_text(encoding="utf-8", errors="replace")
        else:
            # Parse raw text and let index_document chunk it once. Chunking here
            # and again inside index_document duplicated overlap passages and
            # pushed those duplicates to the top of retrieval results.
            text = await asyncio.to_thread(parse_document, rec["path"])
        await asyncio.to_thread(index_document, text, document_id=fid, source=rec["name"])
        rec["status"] = "ready"
    except Exception as e:
        rec["status"], rec["error"] = "failed", str(e)


@router.get("/files/{fid}")
def file_status(fid: str):
    if fid not in FILES:
        raise HTTPException(404, "Unknown file")
    return FILES[fid]


class ChatReq(BaseModel):
    prompt: str
    file_ids: list[str] = []


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def run_query(prompt: str, doc_ids: list[str]) -> dict[str, Any]:
    from api.query_runner import execute_query

    filters: dict[str, Any] | None = None
    if len(doc_ids) == 1:
        filters = {"document_id": doc_ids[0]}
    elif len(doc_ids) > 1:
        filters = {"document_id": {"$in": doc_ids}}

    return execute_query(prompt, filters=filters)


@router.post("/chat")
async def chat(req: ChatReq):
    async def events():
        try:
            for fid in req.file_ids:
                while FILES.get(fid, {}).get("status") in ("uploaded", "parsing"):
                    status = FILES[fid]["status"]
                    yield _sse("status", {"file": fid, "status": status, "state": status})
                    await asyncio.sleep(0.5)
                if FILES.get(fid, {}).get("status") != "ready":
                    reason = FILES.get(fid, {}).get("error") or "unknown file"
                    yield _sse("error", {"message": f"Could not process document: {reason}"})
                    return

            result = await asyncio.to_thread(run_query, req.prompt, req.file_ids)
            evidence = result.get("evidence") or []
            for ev in evidence:
                doc_id = ev.get("document_id") or ev.get("source")
                if doc_id and doc_id in FILES:
                    ev["source"] = FILES[doc_id]["name"]

            yield _sse(
                "meta",
                {
                    "routing": result.get("routing"),
                    "evidence": evidence,
                    "module_results": result.get("module_results") or [],
                    "latency_ms": result.get("latency_ms"),
                },
            )
            words = result["answer"].split(" ")
            for i, word in enumerate(words):
                sep = " " if i < len(words) - 1 else ""
                token_str = word + sep
                yield _sse("token", {"t": token_str, "text": token_str})
                await asyncio.sleep(0.01)
            yield _sse("done", {})
        except Exception:
            logger.exception("Chat stream failed")
            yield _sse("error", {"message": "Something went wrong while processing the chat"})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
