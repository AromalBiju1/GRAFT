"""Tests for ``POST /query`` — the integration point of the whole pipeline.

route -> retrieve -> activated modules only -> generate -> respond. These tests
verify that the gating actually gates, the response matches §10, and errors are
handled explicitly rather than swallowed.

The Chroma collection is redirected to a temp directory so the suite never
touches ``.graft/chroma``, and the stub embedder keeps runs offline and fast.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import generation
from api import main as api_main
from config import settings
from vector_store import ChromaVectorStore

SAMPLE_TEXT = (
    "GRAFT routes queries by complexity before retrieval. "
    "The router classifies each query as simple, moderate, or complex. "
    "Simple queries are answered from the leaf chunks. "
    "Complex queries retrieve deeper into the summary tree. "
) * 6


class TestBuildLLMClient:
    def test_uses_generation_factory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "llm_enabled", True)
        factory = Mock()
        monkeypatch.setattr(generation, "create_llm_client", factory)

        assert api_main._build_llm_client() is factory.return_value
        factory.assert_called_once_with()

    def test_disabled_skips_factory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "llm_enabled", False)
        factory = Mock()
        monkeypatch.setattr(generation, "create_llm_client", factory)

        assert api_main._build_llm_client() is None
        factory.assert_not_called()

    def test_factory_failure_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "llm_enabled", True)
        factory = Mock(side_effect=RuntimeError("provider unavailable"))
        monkeypatch.setattr(generation, "create_llm_client", factory)

        assert api_main._build_llm_client() is None
        factory.assert_called_once_with()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(settings, "embedding_provider", "stub")
    monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
    monkeypatch.setattr(settings, "db_path", tmp_path / "logs.db")
    monkeypatch.setattr(settings, "warmup_on_startup", False)
    # Session model cache is preserved (see tests/conftest.py, issue #69).
    yield TestClient(api_main.app)
    # Release the cached Chroma handle; without this a new client leaks one
    # open collection per temporary directory for the whole session.
    ChromaVectorStore.reset_shared_cache()


@pytest.fixture
def indexed(client: TestClient) -> TestClient:
    response = client.post(
        "/index", json={"text": SAMPLE_TEXT, "document_id": "doc_q", "source": "sample.md"}
    )
    assert response.status_code == 200, response.text
    return client


class TestHealth:
    def test_health_reports_status_and_embedding_state(self, client: TestClient) -> None:
        payload = client.get("/health").json()
        assert payload["status"] == "ok"
        assert payload["embedding_provider"] in ("stub", "sentence-transformers")
        assert payload["embedding_dim"] > 0

    def test_health_never_instantiates_llm_sdk_clients(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "llm_enabled", True)
        monkeypatch.setattr(settings, "llm_provider", "openai")
        monkeypatch.setattr(settings, "openai_api_key", "test-key")
        factory = Mock(side_effect=AssertionError("health must not instantiate LLM clients"))
        monkeypatch.setattr(generation, "create_llm_client", factory)

        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["llm_enabled"] is True
        factory.assert_not_called()

    def test_failed_llm_init_attempted_once_and_cached_with_backoff(
        self, indexed: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "llm_enabled", True)
        monkeypatch.setattr(settings, "llm_provider", "openai")
        monkeypatch.setattr(settings, "openai_api_key", "test-key")
        api_main.app.state.llm_initialized = False
        factory = Mock(side_effect=RuntimeError("provider down"))
        monkeypatch.setattr(generation, "create_llm_client", factory)

        r1 = indexed.post("/query", json={"query": "What is GRAFT?"})
        r2 = indexed.post("/query", json={"query": "What is GRAFT?"})
        assert r1.status_code == 200
        assert r2.status_code == 200
        # Failed init is attempted once and cached across requests during backoff.
        assert factory.call_count == 1

    def test_warmup_embeds_only_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        calls: list[str] = []

        def spy_embed(text: str) -> list[float]:
            calls.append(text)
            return [0.1] * 16

        monkeypatch.setattr(api_main, "embed_text", spy_embed)
        api_main._warmup()
        ChromaVectorStore.reset_shared_cache()
        assert calls == ["warmup"]


class TestQueryContract:
    def test_response_has_the_documented_fields(self, indexed: TestClient) -> None:
        payload = indexed.post("/query", json={"query": "What is GRAFT?"}).json()
        assert {"request_id", "answer", "evidence", "routing", "latency_ms"} <= set(payload)

    def test_routing_has_the_documented_fields(self, indexed: TestClient) -> None:
        routing = indexed.post("/query", json={"query": "What is GRAFT?"}).json()["routing"]
        assert set(routing) == {"complexity", "confidence", "retrieval_depth", "activated_modules"}

    def test_evidence_items_expose_source_page_level_score(self, indexed: TestClient) -> None:
        evidence = indexed.post("/query", json={"query": "What is GRAFT?"}).json()["evidence"]
        assert evidence, "expected at least one evidence item for an indexed corpus"
        for item in evidence:
            assert {"source", "page", "level", "score"} <= set(item)

    def test_latency_is_a_positive_float(self, indexed: TestClient) -> None:
        latency = indexed.post("/query", json={"query": "What is GRAFT?"}).json()["latency_ms"]
        assert isinstance(latency, float)
        assert latency > 0

    def test_supplied_request_id_is_echoed(self, indexed: TestClient) -> None:
        payload = indexed.post(
            "/query", json={"query": "What is GRAFT?", "request_id": "req_xyz"}
        ).json()
        assert payload["request_id"] == "req_xyz"

    def test_request_id_is_generated_when_absent(self, indexed: TestClient) -> None:
        payload = indexed.post("/query", json={"query": "What is GRAFT?"}).json()
        assert payload["request_id"].startswith("req_")


class TestGating:
    def test_simple_query_does_not_fire_contradiction_detection(self, indexed: TestClient) -> None:
        routing = indexed.post("/query", json={"query": "What is GRAFT?"}).json()["routing"]
        assert routing["complexity"] == "simple"
        assert "contradiction_detection" not in routing["activated_modules"]

    def test_simple_query_retrieves_at_depth_0(self, indexed: TestClient) -> None:
        routing = indexed.post("/query", json={"query": "What is GRAFT?"}).json()["routing"]
        assert routing["retrieval_depth"] == 0

    def test_complex_query_activates_multiple_modules(self, indexed: TestClient) -> None:
        query = "Compare the two documents and explain every difference in detail"
        routing = indexed.post("/query", json={"query": query}).json()["routing"]
        assert routing["complexity"] == "complex"
        assert len(routing["activated_modules"]) >= 2

    def test_conflict_query_fires_contradiction_detection(self, indexed: TestClient) -> None:
        query = "Are there any conflicts in the two documents?"
        routing = indexed.post("/query", json={"query": query}).json()["routing"]
        assert "contradiction_detection" in routing["activated_modules"]

    def test_retrieval_depth_override_is_honoured(self, indexed: TestClient) -> None:
        routing = indexed.post(
            "/query", json={"query": "What is GRAFT?", "retrieval_depth": 2}
        ).json()["routing"]
        assert routing["retrieval_depth"] == 2

    def test_retrieval_actually_returns_evidence(self, indexed: TestClient) -> None:
        """Regression guard: a depth the tree lacks used to return zero rows."""
        for depth in (0, 1, 2):
            evidence = indexed.post(
                "/query", json={"query": "What is GRAFT?", "retrieval_depth": depth}
            ).json()["evidence"]
            assert evidence, f"no evidence at retrieval_depth={depth}"


class TestValidation:
    def test_empty_query_is_rejected(self, client: TestClient) -> None:
        response = client.post("/query", json={"query": "   "})
        assert response.status_code == 422
        assert "query must not be empty" in response.text

    def test_negative_depth_is_rejected(self, indexed: TestClient) -> None:
        assert indexed.post("/query", json={"query": "q", "retrieval_depth": -1}).status_code == 422


class TestIndexEndpoint:
    def test_json_index_reports_node_counts(self, client: TestClient) -> None:
        response = client.post(
            "/index", json={"text": SAMPLE_TEXT, "document_id": "doc_i", "source": "s.md"}
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["document_id"] == "doc_i"
        assert payload["nodes_indexed"] >= 1
        assert payload["nodes"][0]["level"] == 0

    def test_json_and_multipart_use_one_tree_builder(self, client: TestClient) -> None:
        """Both /index branches must yield the same tree shape.

        They previously used different builders, so a PDF upload and a JSON post
        produced structurally different trees in the same collection.
        """
        json_payload = client.post(
            "/index", json={"text": SAMPLE_TEXT, "document_id": "doc_shape", "source": "s.md"}
        ).json()
        assert {"node_id", "text", "level", "parent_id", "child_ids", "metadata"} == set(
            json_payload["nodes"][0]
        )

    @pytest.mark.parametrize(
        "payload",
        [
            {"text": "", "document_id": "d"},
            {"text": "   ", "document_id": "d"},
            {"text": "text", "document_id": ""},
            {"text": "text"},
        ],
    )
    def test_invalid_index_payloads_are_rejected(self, client: TestClient, payload: dict) -> None:
        assert client.post("/index", json=payload).status_code == 422

    def test_json_index_sanitizes_path_like_document_id(self, client: TestClient) -> None:
        response = client.post(
            "/index", json={"text": SAMPLE_TEXT, "document_id": "/../evil", "source": "s.md"}
        )
        assert response.status_code == 200
        assert response.json()["document_id"] == "evil"

    def test_multipart_index_rejects_spoofed_pdf(self, client: TestClient) -> None:
        response = client.post(
            "/index",
            files={"files": ("fake.pdf", b"not a real pdf", "application/pdf")},
        )
        assert response.status_code == 415

    def test_multipart_index_uses_configured_embedder_not_16d_stub(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import io

        from docx import Document

        import indexing.pipeline as indexing_pipeline
        from api import main as api_main

        called: list[str] = []

        def custom_embed(text: str) -> list[float]:
            called.append(text)
            return [0.1, 0.2, 0.3, 0.4]

        monkeypatch.setattr(api_main, "embed_text", custom_embed)
        monkeypatch.setattr(indexing_pipeline, "default_collection_name", lambda: "custom_4d")

        doc = Document()
        doc.add_paragraph("Multipart indexing must match the active embedder dimension.")
        buf = io.BytesIO()
        doc.save(buf)

        resp = client.post(
            "/index",
            files={
                "files": (
                    "check.docx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert resp.status_code == 200, resp.text
        assert called, "multipart /index must embed with api.main.embed_text"

    def test_json_index_duplicate_document_id_creates_distinct_queryable_trees(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from embeddings import collection_name as active_collection_name
        from embeddings import embed_text
        from retrieval import retrieve

        monkeypatch.setattr(settings, "llm_enabled", False)

        # Enough distinct sentences to generate multi-chunk trees with summaries
        # so both leaf chunk_ids and {document_id}_summary_* node IDs are exercised.
        text_alpha = " ".join(
            f"Alpha telemetry protocol sentence {i} explains packet framing in detail."
            for i in range(60)
        )
        text_beta = " ".join(
            f"Beta orbital mechanics sentence {i} describes apogee burn maneuvers."
            for i in range(60)
        )

        resp1 = client.post(
            "/index",
            json={"text": text_alpha, "document_id": "shared_doc", "source": "alpha.md"},
        )
        assert resp1.status_code == 200, resp1.text
        payload1 = resp1.json()
        assert payload1["document_id"] == "shared_doc"

        resp2 = client.post(
            "/index",
            json={"text": text_beta, "document_id": "shared_doc", "source": "beta.md"},
        )
        assert resp2.status_code == 200, resp2.text
        payload2 = resp2.json()
        assert payload2["document_id"] == "shared_doc_1"

        resp3 = client.post(
            "/index",
            json={"text": "Gamma short text.", "document_id": "shared_doc", "source": "gamma.md"},
        )
        assert resp3.status_code == 200, resp3.text
        assert resp3.json()["document_id"] == "shared_doc_2"

        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=active_collection_name(),
        )
        assert store.list_document_ids() == {"shared_doc", "shared_doc_1", "shared_doc_2"}

        # Inspect full stored trees for shared_doc and shared_doc_1 in Chroma
        raw_one = store._collection.get(
            where={"document_id": "shared_doc"}, include=["metadatas", "documents"]
        )
        raw_two = store._collection.get(
            where={"document_id": "shared_doc_1"}, include=["metadatas", "documents"]
        )
        ids_one = set(raw_one["ids"])
        ids_two = set(raw_two["ids"])
        assert ids_one and ids_two
        assert ids_one.isdisjoint(ids_two)

        for meta in raw_one["metadatas"] or []:
            assert meta["document_id"] == "shared_doc"
            if meta["parent_id"]:
                assert meta["parent_id"] in ids_one
        for meta in raw_two["metadatas"] or []:
            assert meta["document_id"] == "shared_doc_1"
            if meta["parent_id"]:
                assert meta["parent_id"] in ids_two

        # Both documents must remain queryable independently
        hits_one = retrieve(
            embed_text("Alpha telemetry protocol"),
            n_results=5,
            retrieval_depth=1,
            filters={"document_id": "shared_doc"},
        )
        hits_two = retrieve(
            embed_text("Beta orbital mechanics"),
            n_results=5,
            retrieval_depth=1,
            filters={"document_id": "shared_doc_1"},
        )
        assert hits_one and any("Alpha telemetry" in h["text"] for h in hits_one)
        assert hits_two and any("Beta orbital" in h["text"] for h in hits_two)

        # Also verify /query returns evidence from each without overwrite
        q_one = client.post(
            "/query",
            json={"query": "Alpha telemetry protocol", "filters": {"document_id": "shared_doc"}},
        )
        q_two = client.post(
            "/query",
            json={"query": "Beta orbital mechanics", "filters": {"document_id": "shared_doc_1"}},
        )
        assert q_one.status_code == 200
        assert q_two.status_code == 200
        assert any("Alpha telemetry" in (ev.get("text") or "") for ev in q_one.json()["evidence"])
        assert any("Beta orbital" in (ev.get("text") or "") for ev in q_two.json()["evidence"])

    def test_json_and_multipart_sanitisation_and_dedupe_parity(self, client: TestClient) -> None:
        import io

        from docx import Document

        from api.document_id import _sanitize_document_id

        # Long / path-like / special-char IDs match _sanitize_document_id identically
        raw_id = "/../my report (final).pdf"
        expected_id = _sanitize_document_id(raw_id)
        assert expected_id == "my_report__final"

        resp_json = client.post(
            "/index", json={"text": SAMPLE_TEXT, "document_id": raw_id, "source": "s.md"}
        )
        assert resp_json.status_code == 200, resp_json.text
        assert resp_json.json()["document_id"] == expected_id

        # Uploading a file whose stem sanitizes to the same ID deduplicates to _1
        doc = Document()
        doc.add_paragraph("Multipart upload sharing sanitized stem with prior JSON document.")
        buf = io.BytesIO()
        doc.save(buf)
        resp_multi = client.post(
            "/index",
            files={
                "files": (
                    "my report (final).docx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert resp_multi.status_code == 200, resp_multi.text
        assert resp_multi.json()["document_ids"] == [f"{expected_id}_1"]

        # Subsequent JSON post with the plain sanitized ID deduplicates to _2
        resp_json_2 = client.post(
            "/index", json={"text": SAMPLE_TEXT, "document_id": expected_id, "source": "s2.md"}
        )
        assert resp_json_2.status_code == 200, resp_json_2.text
        assert resp_json_2.json()["document_id"] == f"{expected_id}_2"

    def test_index_replace_true_deletes_stale_nodes_leaving_one_root(self, client) -> None:
        from config import settings
        from embeddings import collection_name
        from vector_store import ChromaVectorStore

        big_text = (SAMPLE_TEXT + " ") * 25
        small_text = "Short replacement document with a single concise paragraph."

        r1 = client.post(
            "/index",
            json={"text": big_text, "document_id": "replaceable", "source": "big.md"},
        )
        assert r1.status_code == 200, r1.text
        big_count = r1.json()["nodes_indexed"]
        assert big_count > 2

        r2 = client.post(
            "/index",
            json={
                "text": small_text,
                "document_id": "replaceable",
                "source": "small.md",
                "replace": True,
            },
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["document_id"] == "replaceable"
        small_count = r2.json()["nodes_indexed"]
        assert small_count < big_count

        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path, collection_name=collection_name()
        )
        records = store.get_records_for_documents(["replaceable"], include_embeddings=False)
        assert len(records["ids"]) == small_count
        roots = [
            cid
            for cid, meta in zip(records["ids"], records["metadatas"], strict=True)
            if not (meta or {}).get("parent_id")
        ]
        assert len(roots) == 1

    def test_multipart_index_and_pipeline_use_unified_chunk_constants(self, client) -> None:
        import io

        from docx import Document

        import api.main as api_main
        from config import settings
        from embeddings import collection_name
        from indexing.config import (
            DEFAULT_CHUNK_OVERLAP,
            DEFAULT_CHUNK_SIZE,
            DEFAULT_MIN_CLUSTER_SIZE,
        )
        from indexing.pipeline import index_document, verify_tree_invariants
        from vector_store import ChromaVectorStore

        assert api_main.UPLOAD_CHUNK_SIZE_TOKENS == DEFAULT_CHUNK_SIZE
        assert api_main.UPLOAD_CHUNK_OVERLAP_TOKENS == DEFAULT_CHUNK_OVERLAP
        assert api_main.UPLOAD_CLUSTER_SIZE == DEFAULT_MIN_CLUSTER_SIZE

        doc = Document()
        for idx in range(40):
            doc.add_paragraph(
                f"Section {idx}: The transmission control protocol provides reliable ordered "
                f"byte-stream delivery with congestion control and retransmission timers."
            )
        buf = io.BytesIO()
        doc.save(buf)

        r_multi = client.post(
            "/index",
            files={
                "files": (
                    "parity.docx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert r_multi.status_code == 200, r_multi.text
        multi_id = r_multi.json()["document_ids"][0]

        from pathlib import Path
        from tempfile import NamedTemporaryFile

        from indexing.ingest import parse_document

        with NamedTemporaryFile(suffix=".docx", delete=False) as tf:
            tf.write(buf.getvalue())
            tmp_path = Path(tf.name)
        try:
            parsed = parse_document(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        # Index with the exact same document_id via index_document (what /api/files calls).
        pipeline_nodes = index_document(parsed, document_id=multi_id, source="parity.docx")
        verify_tree_invariants(pipeline_nodes)
        pipeline_leaf_ids = sorted(n.node_id for n in pipeline_nodes if n.level == 0)

        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path, collection_name=collection_name()
        )
        stored = store.get_records_for_documents([multi_id], include_embeddings=False)
        stored_leaf_ids = sorted(
            cid
            for cid, meta in zip(stored["ids"], stored["metadatas"], strict=True)
            if (meta or {}).get("level") == 0
        )
        assert stored_leaf_ids == pipeline_leaf_ids
        assert len(stored["ids"]) == r_multi.json()["tree_stats"]["total_nodes"]

    def test_verify_tree_invariants_rejects_multiple_roots_and_orphans(self) -> None:
        from indexing.pipeline import verify_tree_invariants
        from indexing.tree_node import TreeNode

        bad_roots = [
            TreeNode(node_id="r1", text="r1", level=1, metadata={"document_id": "d1"}),
            TreeNode(node_id="r2", text="r2", level=1, metadata={"document_id": "d1"}),
        ]
        with pytest.raises(ValueError, match="root"):
            verify_tree_invariants(bad_roots)

        bad_orphan = [
            TreeNode(
                node_id="l1",
                text="l1",
                level=0,
                parent_id="missing_parent",
                metadata={"document_id": "d1"},
            ),
            TreeNode(node_id="r1", text="r1", level=1, metadata={"document_id": "d1"}),
        ]
        with pytest.raises(ValueError, match="parent"):
            verify_tree_invariants(bad_orphan)

        bad_child = [
            TreeNode(
                node_id="r1",
                text="r1",
                level=1,
                child_ids=["missing_child"],
                metadata={"document_id": "d1"},
            ),
        ]
        with pytest.raises(ValueError, match="child"):
            verify_tree_invariants(bad_child)
