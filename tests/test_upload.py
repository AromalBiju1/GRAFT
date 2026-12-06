"""Upload endpoint tests with isolated temporary storage, DB, and Chroma."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import db.logger as db_logger
from api.main import app
from config import settings
from vector_store import ChromaVectorStore


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(settings, "embedding_provider", "stub")
    monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
    monkeypatch.setattr(settings, "db_path", tmp_path / "logs.db")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "warmup_on_startup", False)
    db_logger.init_db()
    with TestClient(app) as c:
        yield c
    ChromaVectorStore.reset_shared_cache()


def test_pdf_upload_indexes_raw_text_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import api.uploads as u
    import indexing.ingest as ingest
    import indexing.pipeline as pipeline

    monkeypatch.setattr(settings, "db_path", tmp_path / "logs.db")
    db_logger.init_db()

    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4\n")
    fid = "test_pdf_upload"
    u.FILES[fid] = {
        "id": fid,
        "name": "doc.pdf",
        "size": path.stat().st_size,
        "path": str(path),
        "status": "uploaded",
        "error": None,
    }
    seen: dict[str, object] = {}

    monkeypatch.setattr(ingest, "parse_document", lambda _path: "raw source text")
    monkeypatch.setattr(
        ingest,
        "ingest_document",
        Mock(side_effect=AssertionError("PDF text must not be chunked before indexing")),
    )

    def fake_index(text: str, *, document_id: str, source: str | None = None) -> None:
        seen["text"] = text
        seen["document_id"] = document_id
        seen["source"] = source

    monkeypatch.setattr(pipeline, "index_document", fake_index)

    try:
        asyncio.run(u._process(fid))
        assert u.FILES[fid]["status"] == "ready"
    finally:
        u.FILES.pop(fid, None)

    assert seen == {
        "text": "raw source text",
        "document_id": fid,
        "source": "doc.pdf",
    }


def test_rejects_wrong_type(client: TestClient) -> None:
    r = client.post("/api/files", files={"file": ("a.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415


def test_rejects_spoofed_pdf(client: TestClient) -> None:
    r = client.post("/api/files", files={"file": ("a.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 415


def test_rejects_too_large(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import api.uploads as u

    monkeypatch.setattr(u, "MAX_UPLOAD_MB", 0)
    r = client.post("/api/files", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 413


def test_default_upload_limit_allows_above_10mb_and_is_configurable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    health = client.get("/health").json()
    assert health["max_upload_mb"] >= 100

    monkeypatch.setattr(settings, "max_upload_mb", 0)
    r = client.post("/api/files", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 413


def test_accepts_txt_and_does_not_leak_server_path(client: TestClient) -> None:
    r = client.post("/api/files", files={"file": ("a.txt", b"hello world", "text/plain")})
    assert r.status_code == 201
    payload = r.json()
    assert payload["name"] == "a.txt"
    assert "path" not in payload
    status_resp = client.get(f"/api/files/{payload['id']}")
    assert status_resp.status_code == 200
    assert "path" not in status_resp.json()


def test_accepts_octet_stream_when_content_matches_extension(client: TestClient) -> None:
    r = client.post(
        "/api/files",
        files={"file": ("notes.txt", b"plain utf8 text", "application/octet-stream")},
    )
    assert r.status_code == 201
    assert r.json()["name"] == "notes.txt"


def test_upload_record_persists_in_sqlite_across_requests(client: TestClient) -> None:
    r = client.post("/api/files", files={"file": ("persist.txt", b"hello", "text/plain")})
    assert r.status_code == 201
    fid = r.json()["id"]

    # Confirm the record is in SQLite (not just an in-memory dict).
    stored = db_logger.get_upload(fid)
    assert stored is not None
    assert stored["name"] == "persist.txt"
    assert stored["status"] == "ready"
    assert Path(stored["path"]).parent == settings.upload_dir


def test_stale_uploads_marked_failed_on_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "db_path", tmp_path / "logs.db")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "warmup_on_startup", False)
    db_logger.init_db()
    db_logger.create_upload("stale_1", "stuck.pdf", 123, tmp_path / "stuck.pdf", status="parsing")

    with TestClient(app) as c:
        resp = c.get("/api/files/stale_1")
        assert resp.status_code == 200
        assert resp.json()["status"] == "failed"
        assert "restart" in (resp.json()["error"] or "").lower()


def test_rejects_txt_with_nul_byte_after_8_bytes(client: TestClient) -> None:
    payload = b"1234567890abcdef\x00binary"
    r = client.post("/api/files", files={"file": ("sneaky.txt", payload, "text/plain")})
    assert r.status_code == 415


def test_strips_windows_directory_prefix_from_filename(client: TestClient) -> None:
    r = client.post(
        "/api/files",
        files={"file": (r"C:\Users\alice\Desktop\notes.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 201
    assert r.json()["name"] == "notes.txt"


def test_cleans_up_uploaded_file_when_db_insert_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api.uploads as u

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(u, "_create_upload_record", boom)
    with pytest.raises(OSError, match="disk full"):
        client.post("/api/files", files={"file": ("fail.txt", b"hello", "text/plain")})
    assert list(settings.upload_dir.glob("*")) == []
