"""Tests for depth-aware retrieval against a real (temp) Chroma collection.

The depth semantics are load-bearing: ``retrieval_depth`` is the *deepest* level
to consider, not the only level. Restricting to a single exact level silently
returned nothing whenever a document's tree lacked that level, which made the
router's simple/moderate/complex split look like it changed nothing.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from config import settings
from embeddings import embed_text
from indexing.pipeline import index_document
from retrieval import MAX_RETRIEVAL_DEPTH, retrieve

DOC_TEXT = (
    "The transmission control protocol provides reliable ordered delivery. "
    "Congestion control uses slow start and a congestion window. "
    "The user datagram protocol is connectionless and offers no reliability. "
    "Ports are 16 bit unsigned integers identifying application endpoints. "
) * 8


@pytest.fixture
def collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A temp Chroma collection seeded with a real multi-level tree.

    Uses the stub embedder (fast/offline). The session model cache is left
    untouched — see ``tests/conftest.py`` (issue #69).
    """
    monkeypatch.setattr(settings, "embedding_provider", "stub")
    monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
    index_document(DOC_TEXT, document_id="doc_r", source="doc.md")
    yield settings.chroma_path


def _levels_present() -> set[int]:
    """Levels actually stored for the seeded document."""
    from vector_store import ChromaVectorStore

    store = ChromaVectorStore(
        persist_path=settings.chroma_path, collection_name=settings.chroma_collection + "_stub_16"
    )
    try:
        found: set[int] = set()
        for level in range(MAX_RETRIEVAL_DEPTH + 1):
            found |= {
                int(h["metadata"]["level"])
                for h in store.query(embed_text("x"), 50, {"level": level})
            }
        return found
    finally:
        store.close()


class TestDepthSemantics:
    def test_depth_0_searches_only_leaves(self, collection: Path) -> None:
        hits = retrieve(embed_text("reliable delivery"), n_results=5, retrieval_depth=0)
        assert hits
        assert {h["metadata"]["level"] for h in hits} == {0}

    def test_depth_includes_shallower_levels(self, collection: Path) -> None:
        """Regression guard: an exact-level filter returned zero rows here."""
        for depth in range(MAX_RETRIEVAL_DEPTH + 1):
            hits = retrieve(embed_text("ports"), n_results=5, retrieval_depth=depth)
            assert hits, f"retrieval_depth={depth} returned nothing"
            assert {h["metadata"]["level"] for h in hits} <= set(range(depth + 1))

    def test_deeper_depth_never_narrows_the_result_set(self, collection: Path) -> None:
        previous: set[str] = set()
        for depth in range(MAX_RETRIEVAL_DEPTH + 1):
            ids = {
                h["chunk_id"]
                for h in retrieve(embed_text("ports"), n_results=20, retrieval_depth=depth)
            }
            assert previous <= ids, f"depth {depth} lost results from depth {depth - 1}"
            previous = ids

    def test_results_are_capped_at_n_results(self, collection: Path) -> None:
        assert len(retrieve(embed_text("ports"), n_results=3, retrieval_depth=2)) <= 3

    def test_results_are_sorted_by_descending_score(self, collection: Path) -> None:
        scores = [
            h["score"] for h in retrieve(embed_text("ports"), n_results=10, retrieval_depth=2)
        ]
        assert scores == sorted(scores, reverse=True)

    def test_chunk_ids_are_not_duplicated_across_levels(self, collection: Path) -> None:
        ids = [
            h["chunk_id"] for h in retrieve(embed_text("ports"), n_results=20, retrieval_depth=2)
        ]
        assert len(ids) == len(set(ids))


class TestClampingAndValidation:
    def test_depth_above_max_is_clamped(self, collection: Path) -> None:
        clamped = retrieve(embed_text("ports"), n_results=5, retrieval_depth=99)
        assert clamped == retrieve(
            embed_text("ports"), n_results=5, retrieval_depth=MAX_RETRIEVAL_DEPTH
        )

    def test_negative_depth_is_clamped_to_leaves(self, collection: Path) -> None:
        assert {
            h["metadata"]["level"]
            for h in retrieve(embed_text("ports"), n_results=5, retrieval_depth=-5)
        } == {0}

    def test_none_depth_searches_every_level(self, collection: Path) -> None:
        hits = retrieve(embed_text("ports"), n_results=30, retrieval_depth=None)
        assert hits
        assert {h["metadata"]["level"] for h in hits} <= set(range(MAX_RETRIEVAL_DEPTH + 1))

    def test_extra_filters_are_merged(self, collection: Path) -> None:
        hits = retrieve(
            embed_text("ports"), n_results=5, retrieval_depth=1, filters={"document_id": "doc_r"}
        )
        assert hits
        assert {h["metadata"]["document_id"] for h in hits} == {"doc_r"}

    def test_empty_embedding_is_rejected(self, collection: Path) -> None:
        with pytest.raises(ValueError):
            retrieve([], n_results=5)

    def test_non_positive_n_results_is_rejected(self, collection: Path) -> None:
        with pytest.raises(ValueError):
            retrieve(embed_text("x"), n_results=0)


class TestShape:
    def test_results_match_the_section_5_contract(self, collection: Path) -> None:
        for hit in retrieve(embed_text("ports"), n_results=3, retrieval_depth=1):
            assert {"chunk_id", "text", "distance", "score", "metadata"} <= set(hit)
            assert isinstance(hit["metadata"], dict)


class TestDenseCacheHotPath:
    def test_leaf_retrieval_performs_zero_chroma_level_filter_queries(
        self, collection: Path
    ) -> None:
        from unittest.mock import patch

        from vector_store import ChromaVectorStore

        # Warm the store snapshot once, then verify hot-path queries touch neither
        # collection.query (no where={"level": 0}) nor collection.get (no full scan).
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        q_vec = embed_text("reliable delivery")
        _ = retrieve(q_vec, n_results=5, retrieval_depth=0)

        with (
            patch.object(
                store._collection,
                "query",
                side_effect=AssertionError("collection.query must not be called"),
            ),
            patch.object(
                store._collection,
                "get",
                side_effect=AssertionError("collection.get must not be called"),
            ),
        ):
            for depth in (0, 1, 2, 99):
                hits = retrieve(q_vec, n_results=5, retrieval_depth=depth)
                assert hits
                if depth == 0:
                    assert {h["metadata"]["level"] for h in hits} == {0}


class TestHybridIndexOptimizations:
    def test_warm_get_hybrid_index_and_retrieve_adaptive_skip_collection_count(
        self, collection: Path
    ) -> None:
        from unittest.mock import patch

        from retrieval import clear_hybrid_index_cache, get_hybrid_index, retrieve_adaptive
        from vector_store import ChromaVectorStore

        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            q_vec = embed_text("reliable delivery")
            first_hits = retrieve_adaptive(
                "reliable delivery", q_vec, retrieval_depth=0, n_results=3
            )
            assert first_hits

            with (
                patch.object(
                    store._collection,
                    "count",
                    side_effect=AssertionError("collection.count must not be called"),
                ),
                patch.object(
                    store._collection,
                    "query",
                    side_effect=AssertionError("collection.query must not be called"),
                ),
                patch.object(
                    store._collection,
                    "get",
                    side_effect=AssertionError("collection.get must not be called"),
                ),
            ):
                idx = get_hybrid_index(store)
                assert idx.leaf_ids
                warm_hits = retrieve_adaptive(
                    "reliable delivery", q_vec, retrieval_depth=0, n_results=3
                )
                assert [h["chunk_id"] for h in warm_hits] == [h["chunk_id"] for h in first_hits]
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_hybrid_index_invalidates_on_store_write(self, collection: Path) -> None:
        from retrieval import clear_hybrid_index_cache, get_hybrid_index, retrieve_adaptive
        from vector_store import ChromaVectorStore

        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            idx_before = get_hybrid_index(store)
            assert "new_doc" not in idx_before.doc_to_leaf_indices

            store.insert(
                "new_leaf_1",
                "new_doc",
                "TLS_AES_128_GCM_SHA256 cipher suite specification",
                embed_text("TLS_AES_128_GCM_SHA256 cipher suite specification"),
                {"level": 0, "node_id": "new_leaf_1"},
            )
            idx_after = get_hybrid_index(store)
            assert idx_after is not idx_before
            assert "new_doc" in idx_after.doc_to_leaf_indices

            hits = retrieve_adaptive(
                "TLS_AES_128_GCM_SHA256",
                embed_text("TLS_AES_128_GCM_SHA256"),
                retrieval_depth=0,
                filters={"document_id": "new_doc"},
            )
            assert [h["chunk_id"] for h in hits] == ["new_leaf_1"]
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_inverted_filters_doc_slicing_and_subwindow_gating(self) -> None:
        import numpy as np

        from retrieval.hybrid_index import HybridIndex, normalize_query_vec

        rng = np.random.default_rng(42)
        n_leaves = 200
        dim = 16
        embs = rng.standard_normal((n_leaves, dim)).astype(np.float32)
        # Pin leaf 5 (in 1706.pdf) closely aligned to unit axis 0, and leaf 150 aligned to axis 1
        embs[5] = np.array([1.0] + [0.0] * (dim - 1), dtype=np.float32)
        embs[150] = np.array([0.0, 1.0] + [0.0] * (dim - 2), dtype=np.float32)

        metas = [
            {
                "document_id": "1706.pdf" if i < 10 else f"doc_{i // 10}",
                "level": 0,
                "tag": "attention" if i == 5 else "other",
                "rank": i,
            }
            for i in range(n_leaves)
        ]
        texts = [
            f"Attention mechanism leaf {i}" if i == 5 else f"Generic background chunk {i}"
            for i in range(n_leaves)
        ]

        # Sub-windows: sub 0 belongs to leaf 150 and aligns strongly with axis 2
        sub_embs = np.zeros((4, dim), dtype=np.float32)
        sub_embs[0, 2] = 0.99
        sub_embs[1:, 3] = 0.50

        index = HybridIndex(
            leaf_ids=[f"leaf_{i}" for i in range(n_leaves)],
            leaf_texts=texts,
            leaf_metadatas=metas,
            leaf_embs=embs,
            summary_ids=["sum_1", "sum_2"],
            summary_texts=["Summary 1", "Summary 2"],
            summary_metadatas=[
                {"document_id": "1706.pdf", "level": 1, "child_ids": "leaf_5,leaf_6"},
                {"document_id": "doc_15", "level": 2, "child_ids": "sum_1,leaf_150"},
            ],
            summary_embs=np.array(
                [[1.0] + [0.0] * (dim - 1), [0.0, 1.0] + [0.0] * (dim - 2)],
                dtype=np.float32,
            ),
            sub_embs=sub_embs,
            sub_to_leaf=[150, 0, 1, 2],
        )

        # 1. O(1) filter_mask & resolve_leaf_indices for single, $in, and compound filters
        mask_single = index.filter_mask({"document_id": "1706.pdf"})
        assert mask_single is not None
        assert int(mask_single.sum()) == 10
        missing_idx = index.resolve_leaf_indices({"document_id": "missing"})
        assert missing_idx is not None
        assert missing_idx.size == 0

        in_idx = index.resolve_leaf_indices({"document_id": {"$in": ["1706.pdf", "doc_15"]}})
        assert in_idx is not None and in_idx.size == 20
        compound_idx = index.resolve_leaf_indices(
            {"document_id": "1706.pdf", "tag": "attention", "rank": {"$gte": 5}}
        )
        assert compound_idx is not None and list(compound_idx) == [5]
        or_idx = index.resolve_leaf_indices({"$or": [{"tag": "attention"}, {"rank": 150}]})
        assert or_idx is not None and set(or_idx.tolist()) == {5, 150}

        # 2. Doc-scoped slicing scores only the 10 rows of 1706.pdf
        q_axis0 = normalize_query_vec([1.0] + [0.0] * (dim - 1))
        doc_idx = index.resolve_leaf_indices({"document_id": "1706.pdf"})
        row_ids, scores = index.leaf_similarity_vector(
            q_axis0, candidate_indices=doc_idx, already_normalized=True
        )
        assert row_ids.shape == (10,)
        assert scores.shape == (10,)
        hits = index.gather_top_k(row_ids, scores, 1)
        assert hits[0]["chunk_id"] == "leaf_5"

        # 3. Confident simple query skips sub-windows; low-confidence query refines top-M
        class _ExplodingSubs:
            shape = (4, dim)

            def __getitem__(self, item: object) -> np.ndarray:
                raise AssertionError("sub_embs must be skipped on confident queries")

        saved_subs = index.sub_embs
        index.sub_embs = _ExplodingSubs()  # type: ignore[assignment]
        _, conf_scores = index.score_leaves(
            q_axis0, candidate_indices=doc_idx, subwindow_threshold=0.45
        )
        assert float(conf_scores.max()) >= 0.99
        index.sub_embs = saved_subs

        # Query aligned with axis 2: leaf_150 has low leaf sim, so sub_embs[0] boosts it
        q_axis2 = normalize_query_vec([0.0, 0.0, 1.0] + [0.0] * (dim - 3))
        all_ids, refined_scores = index.score_leaves(
            q_axis2, candidate_indices=None, subwindow_threshold=0.95, top_m_leaves=200
        )
        top_hit = index.gather_top_k(all_ids, refined_scores, 1)[0]
        assert top_hit["chunk_id"] == "leaf_150"
        assert top_hit["score"] > 0.95

        # 4. Summary indices & BM25 scoped accumulation
        sum_idx = index.resolve_summary_indices(max_level=1, filters={"document_id": "1706.pdf"})
        assert sum_idx is not None and list(sum_idx) == [0]
        sum_rows, sum_scores = index.summary_similarity_vector(
            q_axis0, candidate_indices=sum_idx, already_normalized=True
        )
        assert list(sum_rows) == [0] and float(sum_scores[0]) > 0.99
        bm25 = index.bm25_scores(["attention", "mechanism"], candidate_indices=doc_idx)
        assert bm25.shape == (10,)
        assert int(np.argmax(bm25)) == 5

    def test_retrieve_adaptive_preserves_multihop_diversity_and_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from retrieval import clear_hybrid_index_cache, retrieve_adaptive
        from vector_store import ChromaVectorStore

        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        clear_hybrid_index_cache()
        try:
            with pytest.raises(ValueError):
                retrieve_adaptive("test", [], n_results=5)
            with pytest.raises(ValueError):
                retrieve_adaptive("test", embed_text("test"), n_results=0)

            assert retrieve_adaptive("empty", embed_text("empty")) == []

            from indexing.pipeline import index_document

            index_document(
                "RFC 793 was published in September 1981 and defines TCP.",
                document_id="rfc-editor.org_rfc_rfc793.txt",
                source="rfc793.pdf",
            )
            index_document(
                "RFC 9293 was published in August 2022 and obsoletes RFC 793.",
                document_id="rfc9293",
                source="rfc9293.pdf",
            )

            query = "Comparing RFC 793 with RFC 9293, how many years separate their dates?"
            hits = retrieve_adaptive(
                query,
                embed_text(query),
                retrieval_depth=2,
                activated_modules=["fact_lookup", "multi_hop"],
                n_results=4,
                embedder=embed_text,
            )
            doc_ids = {h["metadata"]["document_id"] for h in hits[:2]}
            assert doc_ids == {"rfc-editor.org_rfc_rfc793.txt", "rfc9293"}

            # Identifier + depth=1 summary expansion + comparison split fallback
            ident_hits = retrieve_adaptive(
                "TLS_AES_128_GCM_SHA256 versus ConvS2S; compare Transformer with BLEU",
                embed_text("TLS_AES_128_GCM_SHA256"),
                retrieval_depth=1,
                n_results=2,
                embedder=embed_text,
            )
            assert ident_hits

            # Explicit document_id filter stays scoped even if confidence is low
            pinned_hits = retrieve_adaptive(
                "unrelated query",
                embed_text("unrelated query"),
                retrieval_depth=0,
                filters={"document_id": "rfc9293"},
                n_results=5,
                subwindow_threshold=0.99,
            )
            assert all(h["metadata"]["document_id"] == "rfc9293" for h in pinned_hits)
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_hybrid_index_operators_fallback_and_cross_proc_refresh(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numpy as np

        from retrieval import clear_hybrid_index_cache, get_hybrid_index, retrieve_adaptive
        from retrieval.hybrid_index import HybridIndex, normalize_query_vec
        from vector_store import ChromaVectorStore

        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        clear_hybrid_index_cache()

        # Cover $and, $eq, $in, $gt/$lt/$lte, unfiltered BM25, and argpartition top-k
        dim = 8
        embs = np.eye(4, dim, dtype=np.float32)
        index = HybridIndex(
            leaf_ids=["l0", "l1", "l2", "l3"],
            leaf_texts=["alpha beta", "gamma delta", "alpha gamma", ""],
            leaf_metadatas=[
                {"document_id": "d1", "level": 0, "score_num": 10},
                {"document_id": "d1", "level": 0, "score_num": 20},
                {"document_id": "d2", "level": 0, "score_num": 30},
                {"document_id": "d2", "level": 0, "score_num": 40},
            ],
            leaf_embs=embs,
            summary_ids=["s1", "s2"],
            summary_texts=["Sum 1", "Sum 2"],
            summary_metadatas=[
                {"document_id": "d1", "level": 1, "child_ids": "l0,l1"},
                {"document_id": "d2", "level": 2, "child_ids": "s1,l2"},
            ],
            summary_embs=embs[:2],
        )
        assert index.resolve_leaf_indices(None) is None
        assert index.filter_mask(None) is None
        and_idx = index.resolve_leaf_indices(
            {"$and": [{"score_num": {"$gt": 5, "$lt": 25}}, {"document_id": {"$eq": "d1"}}]}
        )
        assert and_idx is not None and and_idx.tolist() == [0, 1]
        lte_idx = index.resolve_leaf_indices({"score_num": {"$lte": 10}})
        assert lte_idx is not None and lte_idx.tolist() == [0]
        empty_in = index.resolve_leaf_indices({"document_id": {"$in": ["missing"]}})
        assert empty_in is not None and empty_in.tolist() == []
        lvl2_idx = index.resolve_summary_indices(levels=[2], filters={"document_id": "d2"})
        assert lvl2_idx is not None and lvl2_idx.tolist() == [1]
        assert index.bm25_scores(["alpha"], candidate_indices=None)[0] > 0.0
        assert index.bm25_scores([], candidate_indices=None).sum() == 0.0
        assert (
            len(
                index.gather_top_k(
                    np.arange(4, dtype=np.int32), np.array([4, 3, 2, 1], dtype=np.float32), 2
                )
            )
            == 2
        )

        q = normalize_query_vec([1.0] + [0.0] * (dim - 1))
        assert (
            index.summary_similarity_vector(q, candidate_indices=None, already_normalized=True)[
                0
            ].size
            == 2
        )

        # Cover store._collection.get fallback + throttled stat check + low-confidence widening
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            store.insert_many(
                [
                    {
                        "chunk_id": "c_rfc793",
                        "document_id": "rfc793",
                        "text": "RFC 793 TCP window",
                        "embedding": embed_text("RFC 793 TCP window"),
                        "metadata": {"level": 0, "node_id": "c_rfc793"},
                    },
                    {
                        "chunk_id": "c_other",
                        "document_id": "other_doc",
                        "text": "Unrelated topic",
                        "embedding": embed_text("quantum entanglement"),
                        "metadata": {"level": 0, "node_id": "c_other"},
                    },
                ]
            )
            with monkeypatch.context() as mp:
                mp.setattr(store, "_get_dense_snapshot", lambda: None)
                clear_hybrid_index_cache()
                idx_fallback = get_hybrid_index(store)
                assert len(idx_fallback.leaf_ids) == 2

            # Advance monotonic clock past 1s to exercise _sqlite_fingerprint fast reuse
            import retrieval.hybrid_index as hi

            base_t = 1000.0
            with monkeypatch.context() as mp:
                mp.setattr(hi.time, "monotonic", lambda: base_t)
                clear_hybrid_index_cache()
                idx1 = get_hybrid_index(store)
                mp.setattr(hi.time, "monotonic", lambda: base_t + 2.0)
                idx2 = get_hybrid_index(store)
                assert idx1 is idx2

            # Spec-scoped query that falls back when query matches another doc better
            hits = retrieve_adaptive(
                "RFC 793 quantum entanglement",
                embed_text("quantum entanglement"),
                retrieval_depth=0,
                n_results=2,
            )
            assert any(h["chunk_id"] == "c_other" for h in hits)
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_store_close_does_not_invalidate_hybrid_index(self, collection: Path) -> None:
        from retrieval import clear_hybrid_index_cache, get_hybrid_index
        from vector_store import ChromaVectorStore

        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            idx_before = get_hybrid_index(store)
            ro_store = ChromaVectorStore(
                persist_path=settings.chroma_path,
                collection_name=settings.chroma_collection + "_stub_16",
            )
            _ = ro_store.list_document_ids()
            ro_store.close()

            idx_after = get_hybrid_index(store)
            assert idx_after is idx_before
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_modifying_middle_chunk_invalidates_subwindows_and_npz_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from retrieval import clear_hybrid_index_cache, get_hybrid_index
        from vector_store import ChromaVectorStore

        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        clear_hybrid_index_cache()

        embed_calls: list[int] = []

        def sub_embedder(texts: Sequence[str]) -> list[list[float]]:
            embed_calls.append(len(texts))
            return [embed_text(t) for t in texts]

        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        npz_path = tmp_path / "subwindows.npz"
        try:
            long_a = " ".join(f"alpha{i}" for i in range(50))
            long_m1 = " ".join(f"middleone{i}" for i in range(50))
            long_m2 = " ".join(f"middletwo{i}" for i in range(50))
            long_z = " ".join(f"omega{i}" for i in range(50))

            store.insert_many(
                [
                    {
                        "chunk_id": "c_first",
                        "document_id": "doc_mid",
                        "text": long_a,
                        "embedding": embed_text(long_a),
                        "metadata": {"level": 0, "node_id": "c_first"},
                    },
                    {
                        "chunk_id": "c_mid",
                        "document_id": "doc_mid",
                        "text": long_m1,
                        "embedding": embed_text(long_m1),
                        "metadata": {"level": 0, "node_id": "c_mid"},
                    },
                    {
                        "chunk_id": "c_last",
                        "document_id": "doc_mid",
                        "text": long_z,
                        "embedding": embed_text(long_z),
                        "metadata": {"level": 0, "node_id": "c_last"},
                    },
                ]
            )

            idx1 = get_hybrid_index(
                store, subwindow_embedder=sub_embedder, subwindow_cache_path=npz_path
            )
            assert len(embed_calls) == 1
            assert idx1.sub_embs.shape[0] > 0

            # Warm hit from .npz with unchanged middle chunk should not re-embed
            clear_hybrid_index_cache()
            idx_cached = get_hybrid_index(
                store, subwindow_embedder=sub_embedder, subwindow_cache_path=npz_path
            )
            assert len(embed_calls) == 1
            assert idx_cached.content_digest == idx1.content_digest

            # Modify ONLY middle chunk (same len(leaf_ids) == 3, same first/last IDs)
            store.insert(
                "c_mid",
                "doc_mid",
                long_m2,
                embed_text(long_m2),
                {"level": 0, "node_id": "c_mid"},
            )
            idx2 = get_hybrid_index(
                store, subwindow_embedder=sub_embedder, subwindow_cache_path=npz_path
            )
            assert idx2.content_digest != idx1.content_digest
            assert len(embed_calls) == 2
            # Only c_mid's windows were embedded on incremental update
            assert embed_calls[-1] == 2

            # Reloading from .npz with fresh cache uses the invalidated/rebuilt sub-windows
            clear_hybrid_index_cache()
            idx_reloaded = get_hybrid_index(
                store, subwindow_embedder=sub_embedder, subwindow_cache_path=npz_path
            )
            assert len(embed_calls) == 2
            assert idx_reloaded.content_digest == idx2.content_digest
            assert idx_reloaded.sub_embs.shape == idx2.sub_embs.shape
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_adding_one_doc_to_3972_node_store_skips_untouched_docs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import numpy as np

        import retrieval.hybrid_index as hi
        from retrieval import clear_hybrid_index_cache, get_hybrid_index
        from vector_store import ChromaVectorStore

        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        clear_hybrid_index_cache()

        n_leaves, n_sum, dim = 3039, 933, 16
        rng = np.random.default_rng(11)
        embs = rng.standard_normal((n_leaves + n_sum, dim)).astype(np.float32)
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        sub_calls: list[int] = []

        def sub_embedder(texts: Sequence[str]) -> list[list[float]]:
            sub_calls.append(len(texts))
            return [embed_text(t) for t in texts]

        try:
            records: list[dict[str, object]] = []
            for i in range(n_leaves):
                records.append(
                    {
                        "chunk_id": f"leaf_{i}",
                        "document_id": f"doc_{i // 50}",
                        "text": f"corpus token_{i} background",
                        "embedding": embs[i].tolist(),
                        "metadata": {"level": 0, "node_id": f"leaf_{i}"},
                    }
                )
            for i in range(n_sum):
                records.append(
                    {
                        "chunk_id": f"sum_{i}",
                        "document_id": f"doc_{i // 20}",
                        "text": f"summary {i}",
                        "embedding": embs[n_leaves + i].tolist(),
                        "metadata": {"level": 1, "node_id": f"sum_{i}"},
                    }
                )
            store.insert_many(records)

            idx1 = get_hybrid_index(store, subwindow_embedder=sub_embedder)
            assert len(idx1.leaf_ids) == n_leaves
            assert sub_calls == [n_leaves]

            # Add 1 new doc (3 leaves); untouched docs must not be re-tokenized or re-embedded
            tok_calls: list[str] = []
            orig_tokenize = hi._tokenize

            def counting_tokenize(text: str) -> list[str]:
                tok_calls.append(text)
                return orig_tokenize(text)

            with monkeypatch.context() as mp:
                mp.setattr(hi, "_tokenize", counting_tokenize)
                store.insert_many(
                    [
                        {
                            "chunk_id": f"new_l_{j}",
                            "document_id": "new_upload_doc",
                            "text": f"fresh upload chunk {j}",
                            "embedding": embed_text(f"fresh upload chunk {j}"),
                            "metadata": {"level": 0, "node_id": f"new_l_{j}"},
                        }
                        for j in range(3)
                    ]
                )
                idx2 = get_hybrid_index(store, subwindow_embedder=sub_embedder)

            assert len(idx2.leaf_ids) == n_leaves + 3
            assert len(tok_calls) == 3
            assert sub_calls == [n_leaves, 3]
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_concurrent_cold_start_and_background_rebuild(
        self, collection: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading
        import time

        import retrieval.hybrid_index as hi
        from retrieval import clear_hybrid_index_cache, get_hybrid_index
        from vector_store import ChromaVectorStore

        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            build_count = 0
            count_lock = threading.Lock()
            orig_from_store = hi.HybridIndex.from_store

            @classmethod  # type: ignore[misc]
            def slow_from_store(
                cls: type[hi.HybridIndex], s: ChromaVectorStore, **kw: object
            ) -> hi.HybridIndex:
                nonlocal build_count
                with count_lock:
                    build_count += 1
                time.sleep(0.03)
                return orig_from_store(s, **kw)  # type: ignore[arg-type]

            with monkeypatch.context() as mp:
                mp.setattr(hi.HybridIndex, "from_store", slow_from_store)
                n_threads = 6
                barrier = threading.Barrier(n_threads)
                results: list[hi.HybridIndex] = []
                res_lock = threading.Lock()

                def worker() -> None:
                    barrier.wait(timeout=5.0)
                    idx = get_hybrid_index(store)
                    with res_lock:
                        results.append(idx)

                threads = [threading.Thread(target=worker) for _ in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)

            assert build_count == 1
            assert len(results) == n_threads
            assert len({id(r) for r in results}) == 1

            # Copy-on-write background rebuild serves previous immutable snapshot immediately
            idx_before = results[0]
            gate = threading.Event()
            orig_fetch = store.get_records_for_documents

            def gated_fetch(doc_ids: set[str] | list[str], **kw: object) -> dict[str, object]:
                gate.wait(timeout=5.0)
                return orig_fetch(doc_ids, **kw)  # type: ignore[arg-type]

            with monkeypatch.context() as mp:
                mp.setattr(store, "get_records_for_documents", gated_fetch)
                store.insert(
                    "bg_leaf_1",
                    "bg_doc",
                    "background refresh leaf",
                    embed_text("background refresh leaf"),
                    {"level": 0, "node_id": "bg_leaf_1"},
                )
                served = get_hybrid_index(store, allow_stale_during_rebuild=True)
                assert served is idx_before
                gate.set()

                # Wait briefly for background single-flight swap to finish
                for _ in range(50):
                    curr = get_hybrid_index(store, allow_stale_during_rebuild=True)
                    if curr is not idx_before:
                        break
                    time.sleep(0.01)
                swapped = get_hybrid_index(store)
                assert swapped is not idx_before
                assert "bg_doc" in swapped.doc_to_leaf_indices
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()


class TestIssue115BatchMultiHopAndReranker:
    def test_score_leaves_batch_matches_single_scores(self, collection: Path) -> None:
        import numpy as np

        from retrieval import clear_hybrid_index_cache, get_hybrid_index
        from retrieval.hybrid_index import normalize_query_vec
        from vector_store import ChromaVectorStore

        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            idx = get_hybrid_index(store)
            q1 = normalize_query_vec(embed_text("reliable ordered delivery"))
            q2 = normalize_query_vec(embed_text("ports unsigned integers"))
            q_batch = np.vstack([q1, q2])

            rows_b, scores_b = idx.score_leaves_batch(q_batch)
            rows_1, s1 = idx.score_leaves(q1, use_subwindows=False)
            rows_2, s2 = idx.score_leaves(q2, use_subwindows=False)

            assert np.array_equal(rows_b, rows_1)
            assert np.array_equal(rows_b, rows_2)
            assert scores_b.shape == (2, rows_b.size)
            assert np.allclose(scores_b[0], s1, atol=1e-5)
            assert np.allclose(scores_b[1], s2, atol=1e-5)
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_multi_hop_batches_embeddings_in_single_embed_texts_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from retrieval import clear_hybrid_index_cache, retrieve_adaptive
        from vector_store import ChromaVectorStore

        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            store.insert_many(
                [
                    {
                        "chunk_id": "c_793",
                        "document_id": "rfc793",
                        "text": "RFC 793 defines TCP published in September 1981.",
                        "embedding": embed_text("RFC 793 defines TCP published in September 1981."),
                        "metadata": {"level": 0, "node_id": "c_793"},
                    },
                    {
                        "chunk_id": "c_9293",
                        "document_id": "rfc9293",
                        "text": "RFC 9293 obsoletes RFC 793 published in August 2022.",
                        "embedding": embed_text(
                            "RFC 9293 obsoletes RFC 793 published in August 2022."
                        ),
                        "metadata": {"level": 0, "node_id": "c_9293"},
                    },
                ]
            )

            single_calls: list[str] = []
            batch_calls: list[list[str]] = []

            def spy_embed(text: str) -> list[float]:
                single_calls.append(text)
                return embed_text(text)

            def spy_embed_texts(texts: list[str]) -> list[list[float]]:
                batch_calls.append(list(texts))
                return [embed_text(t) for t in texts]

            spy_embed.embed_texts = spy_embed_texts  # type: ignore[attr-defined]

            query = "Compare RFC 793 and RFC 9293 publication dates"
            hits = retrieve_adaptive(
                query,
                embed_text(query),
                retrieval_depth=2,
                activated_modules=["fact_lookup", "multi_hop"],
                n_results=2,
                embedder=spy_embed,
            )
            assert hits
            assert single_calls == []
            assert len(batch_calls) == 1
            assert len(batch_calls[0]) >= 2
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_multi_hop_skips_when_primary_hits_satisfy_all_targets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from retrieval import clear_hybrid_index_cache, retrieve_adaptive
        from vector_store import ChromaVectorStore

        monkeypatch.setattr(settings, "embedding_provider", "stub")
        monkeypatch.setattr(settings, "chroma_path", tmp_path / "chroma")
        clear_hybrid_index_cache()
        store = ChromaVectorStore.shared(
            persist_path=settings.chroma_path,
            collection_name=settings.chroma_collection + "_stub_16",
        )
        try:
            q = "Compare RFC 793 and RFC 9293 TCP dates"
            q_emb = embed_text(q)
            store.insert_many(
                [
                    {
                        "chunk_id": f"{did}_{i}",
                        "document_id": did,
                        "text": f"{did.upper()} TCP specification detail {i}",
                        "embedding": list(q_emb),
                        "metadata": {"level": 0, "node_id": f"{did}_{i}"},
                    }
                    for did in ("rfc793", "rfc9293")
                    for i in range(2)
                ]
            )

            batch_calls: list[list[str]] = []

            def spy_embed(text: str) -> list[float]:
                raise AssertionError(f"unexpected single embedder call: {text}")

            def spy_embed_texts(texts: list[str]) -> list[list[float]]:
                batch_calls.append(list(texts))
                return [embed_text(t) for t in texts]

            spy_embed.embed_texts = spy_embed_texts  # type: ignore[attr-defined]
            trace: dict[str, object] = {}
            hits = retrieve_adaptive(
                q,
                q_emb,
                retrieval_depth=2,
                activated_modules=["fact_lookup", "multi_hop"],
                n_results=4,
                embedder=spy_embed,
                trace=trace,
            )
            assert len(hits) == 4
            assert batch_calls == []
            assert trace.get("multi_hop_skipped") is True
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()

    def test_reranker_cascade_skips_when_margin_clear_and_targets_covered(self) -> None:
        from retrieval.reranker import rerank_candidates

        class SpyReranker:
            backend = "spy"

            def __init__(self) -> None:
                self.calls = 0

            def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
                self.calls += 1
                return [float(i) for i in range(len(pairs))]

        spy = SpyReranker()
        cands = [
            {
                "chunk_id": "a",
                "text": "doc A hit",
                "score": 0.90,
                "metadata": {"document_id": "d1"},
            },
            {
                "chunk_id": "b",
                "text": "doc B hit",
                "score": 0.65,
                "metadata": {"document_id": "d2"},
            },
            {
                "chunk_id": "c",
                "text": "doc C hit",
                "score": 0.40,
                "metadata": {"document_id": "d3"},
            },
        ]
        trace: dict[str, object] = {}
        out = rerank_candidates(
            "query",
            cands,
            top_k=2,
            targets=("d1", "d2"),
            margin=0.08,
            reranker=spy,
            trace=trace,
        )
        assert spy.calls == 0
        assert [h["chunk_id"] for h in out] == ["a", "b"]
        assert trace["reranker_skipped"] is True
        assert trace["reranker_skip_count"] == 1
        assert trace["reranker_candidates_scored"] == 0

    def test_reranker_runs_when_margin_tight_or_target_missing(self) -> None:
        from retrieval.reranker import rerank_candidates

        class SpyReranker:
            backend = "spy"

            def __init__(self) -> None:
                self.seen_lens: list[int] = []

            def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
                self.seen_lens.append(len(pairs))
                return [1.0 if "winner" in txt else 0.0 for _, txt in pairs]

        spy = SpyReranker()
        # Tight margin triggers reranking.
        tight = [
            {"chunk_id": "a", "text": "loser", "score": 0.72, "metadata": {"document_id": "d1"}},
            {"chunk_id": "b", "text": "winner", "score": 0.70, "metadata": {"document_id": "d2"}},
        ]
        trace1: dict[str, object] = {}
        out1 = rerank_candidates("query", tight, top_k=2, margin=0.08, reranker=spy, trace=trace1)
        assert len(spy.seen_lens) == 1
        assert trace1["reranker_skipped"] is False
        assert trace1["reranker_skip_count"] == 0
        assert trace1["reranker_candidates_scored"] == 2
        assert out1[0]["chunk_id"] == "b"

        # Clear margin but missing target doc in top_k still triggers reranking.
        missing_target = [
            {"chunk_id": "a", "text": "first", "score": 0.92, "metadata": {"document_id": "d1"}},
            {"chunk_id": "b", "text": "second", "score": 0.60, "metadata": {"document_id": "d1"}},
            {"chunk_id": "c", "text": "winner", "score": 0.50, "metadata": {"document_id": "d2"}},
        ]
        trace2: dict[str, object] = {}
        _ = rerank_candidates(
            "query",
            missing_target,
            top_k=2,
            targets=("d1", "d2"),
            margin=0.08,
            reranker=spy,
            trace=trace2,
        )
        assert len(spy.seen_lens) == 2
        assert trace2["reranker_skipped"] is False

    def test_reranker_caps_candidates_by_complexity(self) -> None:
        from retrieval.reranker import rerank_candidates

        class SpyReranker:
            backend = "spy"

            def __init__(self) -> None:
                self.seen_lens: list[int] = []

            def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
                self.seen_lens.append(len(pairs))
                return [0.5] * len(pairs)

        spy = SpyReranker()
        cands = [
            {
                "chunk_id": f"c{i}",
                "text": f"passage {i}",
                "score": 0.5,
                "metadata": {"document_id": "d1"},
            }
            for i in range(20)
        ]
        _ = rerank_candidates("q", cands, top_k=5, complexity="moderate", reranker=spy)
        _ = rerank_candidates("q", cands, top_k=5, complexity="complex", reranker=spy)
        assert spy.seen_lens == [10, 16]

    def test_retrieve_adaptive_records_reranker_trace(
        self, collection: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from retrieval import clear_hybrid_index_cache, retrieve_adaptive
        from vector_store import ChromaVectorStore

        class SpyReranker:
            backend = "spy"

            def __init__(self) -> None:
                self.calls = 0

            def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
                self.calls += 1
                return [0.5] * len(pairs)

        monkeypatch.setattr(settings, "enable_reranker", True)
        clear_hybrid_index_cache()
        try:
            spy = SpyReranker()
            trace: dict[str, object] = {}
            q = "ports unsigned integers"
            hits = retrieve_adaptive(
                q,
                embed_text(q),
                retrieval_depth=1,
                n_results=3,
                reranker=spy,
                trace=trace,
            )
            assert hits
            assert "reranker_skip_count" in trace
        finally:
            clear_hybrid_index_cache()
            ChromaVectorStore.reset_shared_cache()
