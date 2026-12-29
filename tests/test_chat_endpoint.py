"""SSE chat endpoint tests with isolated temporary storage, DB, and Chroma."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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
        c.post(
            "/index",
            json={
                "text": "GRAFT is an adaptive RAG framework with hierarchical trees.",
                "document_id": "seed_doc",
                "source": "seed.md",
            },
        )
        yield c
    ChromaVectorStore.reset_shared_cache()


def parse_sse_events(response_text: str) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    blocks = response_text.strip().split("\n\n")
    for block in blocks:
        if not block.strip():
            continue
        lines = block.split("\n")
        event_name = None
        data: Any = None
        for line in lines:
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                raw_data = line[len("data: ") :].strip()
                try:
                    data = json.loads(raw_data)
                except Exception:
                    data = raw_data
        if event_name:
            events.append((event_name, data))
    return events


def test_chat_rejects_empty_prompt(client: TestClient) -> None:
    r = client.post("/api/chat", json={"prompt": "   ", "file_ids": []})
    assert r.status_code == 422


def test_chat_corpus_query(client: TestClient) -> None:
    r = client.post("/api/chat", json={"prompt": "What is GRAFT?", "file_ids": []})
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]

    events = parse_sse_events(r.text)
    event_names = [e[0] for e in events]

    assert "meta" in event_names
    assert "token" in event_names
    assert "done" in event_names

    meta_event = next(e[1] for e in events if e[0] == "meta")
    assert "routing" in meta_event
    assert "complexity" in meta_event["routing"]
    assert "evidence" in meta_event
    assert isinstance(meta_event["evidence"], list)
    assert "module_results" in meta_event
    assert isinstance(meta_event["module_results"], list)
    assert "latency_ms" in meta_event

    tokens = [e[1]["text"] for e in events if e[0] == "token"]
    assert len(tokens) > 0
    full_answer = "".join(tokens)
    assert len(full_answer.strip()) > 0


def test_chat_unknown_file(client: TestClient) -> None:
    payload = {"prompt": "Summarize this", "file_ids": ["does_not_exist_123"]}
    r = client.post("/api/chat", json=payload)
    assert r.status_code == 200

    events = parse_sse_events(r.text)
    event_names = [e[0] for e in events]
    assert "error" in event_names
    err_event = next(e[1] for e in events if e[0] == "error")
    assert "Could not process document" in err_event["message"]


def test_chat_document_query(client: TestClient) -> None:
    content = b"GRAFT is an adaptive RAG system that constructs hierarchical tree nodes."
    upload_resp = client.post(
        "/api/files",
        files={"file": ("sample_test_doc.txt", content, "text/plain")},
    )
    assert upload_resp.status_code == 201
    fid = upload_resp.json()["id"]

    for _ in range(50):
        stat_resp = client.get(f"/api/files/{fid}")
        assert stat_resp.status_code == 200
        status = stat_resp.json()["status"]
        if status == "ready":
            break
        if status == "failed":
            raise AssertionError(f"Indexing failed: {stat_resp.json().get('error')}")
        time.sleep(0.1)
    else:
        raise TimeoutError("File processing took too long")

    chat_resp = client.post(
        "/api/chat",
        json={"prompt": "What does GRAFT construct?", "file_ids": [fid]},
    )
    assert chat_resp.status_code == 200

    events = parse_sse_events(chat_resp.text)
    event_names = [e[0] for e in events]
    assert "meta" in event_names
    assert "token" in event_names
    assert "done" in event_names
    meta_idx = event_names.index("meta")
    first_token_idx = event_names.index("token")
    assert meta_idx < first_token_idx
    assert event_names[-1] == "done"

    meta_event = next(e[1] for e in events if e[0] == "meta")
    assert "routing" in meta_event
    assert "complexity" in meta_event["routing"]
    evidence = meta_event.get("evidence", [])
    assert len(evidence) > 0
    assert all(ev.get("document_id") == fid for ev in evidence)
    assert all(ev.get("source") == "sample_test_doc.txt" for ev in evidence)

    # 4. Querying "All corpus" (file_ids=[]) should still resolve uploaded filename, not raw UUID
    all_corpus_resp = client.post(
        "/api/chat",
        json={"prompt": "What does GRAFT construct?", "file_ids": []},
    )
    assert all_corpus_resp.status_code == 200
    all_events = parse_sse_events(all_corpus_resp.text)
    all_meta = next(e[1] for e in all_events if e[0] == "meta")
    all_evidence = all_meta.get("evidence", [])
    matching = [ev for ev in all_evidence if ev.get("document_id") == fid]
    if matching:
        assert all(ev.get("source") == "sample_test_doc.txt" for ev in matching)


def test_chat_multi_document_filter(client: TestClient) -> None:
    docs = [
        ("alpha.txt", b"Alpha policy states that remote backups run nightly at midnight."),
        ("beta.txt", b"Beta policy states that encryption keys rotate every thirty days."),
    ]
    fids: list[str] = []
    for filename, content in docs:
        upload_resp = client.post(
            "/api/files",
            files={"file": (filename, content, "text/plain")},
        )
        assert upload_resp.status_code == 201
        fid = upload_resp.json()["id"]
        fids.append(fid)
        for _ in range(50):
            stat_resp = client.get(f"/api/files/{fid}")
            assert stat_resp.status_code == 200
            status = stat_resp.json()["status"]
            if status == "ready":
                break
            if status == "failed":
                raise AssertionError(f"Indexing failed: {stat_resp.json().get('error')}")
            time.sleep(0.1)
        else:
            raise TimeoutError("File processing took too long")

    chat_resp = client.post(
        "/api/chat",
        json={"prompt": "What do the alpha and beta policies state?", "file_ids": fids},
    )
    assert chat_resp.status_code == 200
    events = parse_sse_events(chat_resp.text)
    event_names = [e[0] for e in events]
    assert event_names.index("meta") < event_names.index("token")
    assert event_names[-1] == "done"

    meta_event = next(e[1] for e in events if e[0] == "meta")
    evidence = meta_event.get("evidence", [])
    assert len(evidence) > 0
    assert all(ev.get("document_id") in fids for ev in evidence)
    assert all(ev.get("document_id") != "seed_doc" for ev in evidence)


def test_chat_streams_real_tokens_preserving_whitespace(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api.main as api_main

    def fake_llm(prompt: str) -> str:
        return "unused"

    fake_llm.stream = lambda prompt, **_kw: iter(["Line 1\n", "  - bullet", "  two"])  # type: ignore[attr-defined]
    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(api_main, "_get_cached_llm_client", lambda _app: fake_llm)

    resp = client.post("/api/chat", json={"prompt": "What is GRAFT?", "file_ids": []})
    assert resp.status_code == 200
    events = parse_sse_events(resp.text)
    assert "error" not in [e[0] for e in events], f"Unexpected error SSE: {events!r}"
    tokens = [e[1]["text"] for e in events if e[0] == "token"]
    assert tokens == ["Line 1\n", "  - bullet", "  two"], f"events={events!r}"
    assert "".join(tokens) == "Line 1\n  - bullet  two"
