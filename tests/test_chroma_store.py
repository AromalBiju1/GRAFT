"""Focused integration tests for the ChromaDB vector-store wrapper."""

import gc
import tempfile
import time
import unittest

from vector_store import ChromaVectorStore


class ChromaVectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.store = ChromaVectorStore(persist_path=self.temp_directory.name)

    def tearDown(self) -> None:
        self.store.close()
        gc.collect()
        # Chroma may release SQLite/HNSW handles asynchronously on Windows.
        for attempt in range(20):
            try:
                self.temp_directory.cleanup()
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)

    def test_insert_and_query_returns_expected_node_and_metadata(self) -> None:
        self.store.insert(
            chunk_id="chunk_001",
            document_id="doc_001",
            text="Example leaf chunk",
            embedding=[1.0, 0.0, 0.0],
            metadata={
                "node_id": "node_001",
                "level": 0,
                "source": "example.pdf",
                "page": 1,
                "node_type": "leaf",
            },
        )

        results = self.store.query([1.0, 0.0, 0.0])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk_id"], "chunk_001")
        self.assertEqual(results[0]["text"], "Example leaf chunk")
        self.assertAlmostEqual(results[0]["distance"], 0.0)
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertEqual(results[0]["metadata"]["document_id"], "doc_001")
        self.assertEqual(results[0]["metadata"]["node_id"], "node_001")
        self.assertEqual(results[0]["metadata"]["source"], "example.pdf")
        self.assertEqual(results[0]["metadata"]["page"], 1)

    def test_query_applies_metadata_filter(self) -> None:
        self.store.insert(
            "chunk_leaf",
            "doc_001",
            "Leaf node",
            [1.0, 0.0, 0.0],
            {"node_id": "node_leaf", "level": 0},
        )
        self.store.insert(
            "chunk_summary",
            "doc_001",
            "Summary node",
            [0.9, 0.1, 0.0],
            {"node_id": "node_summary", "level": 1},
        )

        results = self.store.query([1.0, 0.0, 0.0], n_results=5, filters={"level": 1})

        self.assertEqual([result["chunk_id"] for result in results], ["chunk_summary"])
        self.assertTrue(all(result["metadata"]["level"] == 1 for result in results))

    def test_upsert_replaces_an_existing_chunk(self) -> None:
        self.store.insert("chunk_001", "doc_001", "Old", [1.0, 0.0], {"level": 0})
        self.store.insert("chunk_001", "doc_001", "New", [1.0, 0.0], {"level": 1})

        results = self.store.query([1.0, 0.0])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], "New")
        self.assertEqual(results[0]["metadata"]["level"], 1)

    def test_list_document_ids_returns_distinct_stored_ids(self) -> None:
        self.assertEqual(self.store.list_document_ids(), set())
        self.store.insert("c1", "doc_a", "Text A1", [1.0, 0.0], {"level": 0})
        self.store.insert("c2", "doc_a", "Text A2", [0.9, 0.1], {"level": 0})
        self.store.insert("c3", "doc_b", "Text B1", [0.0, 1.0], {"level": 0})
        self.assertEqual(self.store.list_document_ids(), {"doc_a", "doc_b"})

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.store.insert("", "doc_001", "Text", [1.0], {})
        with self.assertRaises(ValueError):
            self.store.insert("chunk_001", "doc_001", "Text", [], {})
        with self.assertRaises(ValueError):
            self.store.query([1.0], n_results=0)

    def test_query_uses_dense_cache_without_collection_query(self) -> None:
        from unittest.mock import patch

        self.store.insert_many(
            [
                {
                    "chunk_id": "leaf_a",
                    "document_id": "doc_1",
                    "text": "Leaf A",
                    "embedding": [1.0, 0.0, 0.0],
                    "metadata": {"node_id": "leaf_a", "level": 0},
                },
                {
                    "chunk_id": "leaf_b",
                    "document_id": "doc_2",
                    "text": "Leaf B",
                    "embedding": [0.8, 0.6, 0.0],
                    "metadata": {"node_id": "leaf_b", "level": 0},
                },
                {
                    "chunk_id": "sum_1",
                    "document_id": "doc_1",
                    "text": "Summary 1",
                    "embedding": [0.99, 0.14, 0.0],
                    "metadata": {"node_id": "sum_1", "level": 1},
                },
            ]
        )

        with patch.object(
            self.store._collection,
            "query",
            side_effect=AssertionError("collection.query must not be called"),
        ):
            leaves = self.store.query([1.0, 0.0, 0.0], n_results=5, filters={"level": 0})
            all_hits = self.store.query([1.0, 0.0, 0.0], n_results=5, filters=None)
            doc_hits = self.store.query(
                [1.0, 0.0, 0.0], n_results=5, filters={"document_id": "doc_2"}
            )

        self.assertEqual([r["chunk_id"] for r in leaves], ["leaf_a", "leaf_b"])
        self.assertEqual([r["chunk_id"] for r in all_hits], ["leaf_a", "sum_1", "leaf_b"])
        self.assertEqual([r["chunk_id"] for r in doc_hits], ["leaf_b"])

    def test_dense_cache_invalidates_across_instances_on_level_change(self) -> None:
        other = ChromaVectorStore(
            persist_path=self.temp_directory.name, collection_name=self.store.collection_name
        )
        try:
            self.store.insert("n1", "doc_1", "Leaf text", [1.0, 0.0], {"level": 0})
            self.assertEqual(other.max_level(), 0)
            self.assertEqual(
                [r["chunk_id"] for r in other.query([1.0, 0.0], filters={"level": 0})], ["n1"]
            )
            self.assertEqual(other.query([1.0, 0.0], filters={"level": 1}), [])

            # Re-insert same chunk_id promoted to level 1 via the first instance.
            self.store.insert("n1", "doc_1", "Promoted summary", [1.0, 0.0], {"level": 1})
            self.assertEqual(other.max_level(), 1)
            self.assertEqual(other.query([1.0, 0.0], filters={"level": 0}), [])
            promoted = other.query([1.0, 0.0], filters={"level": 1})
            self.assertEqual([r["chunk_id"] for r in promoted], ["n1"])
            self.assertEqual(promoted[0]["text"], "Promoted summary")
        finally:
            other.close()

    def test_dense_cache_handles_zero_vectors_and_filters_and_fallback(self) -> None:
        from unittest.mock import patch

        self.store.insert_many(
            [
                {
                    "chunk_id": "l0_d1",
                    "document_id": "d1",
                    "text": "L0 D1",
                    "embedding": [1.0, 0.0],
                    "metadata": {"level": 0, "tag": "alpha", "flag": True},
                },
                {
                    "chunk_id": "l1_d1",
                    "document_id": "d1",
                    "text": "L1 D1",
                    "embedding": [0.9, 0.435],
                    "metadata": {"level": 1, "tag": "beta"},
                },
                {
                    "chunk_id": "l3_d2",
                    "document_id": "d2",
                    "text": "L3 D2",
                    "embedding": [0.0, 1.0],
                    "metadata": {"level": 3, "tag": "alpha"},
                },
                {
                    "chunk_id": "zero_vec",
                    "document_id": "d2",
                    "text": "Zero",
                    "embedding": [0.0, 0.0],
                    "metadata": {"level": 0, "tag": "zero"},
                },
            ]
        )

        # Zero query vector produces distance 1.0 and score 0.0.
        zero_hits = self.store.query([0.0, 0.0], n_results=4)
        self.assertEqual(len(zero_hits), 4)
        self.assertTrue(all(h["distance"] == 1.0 and h["score"] == 0.0 for h in zero_hits))

        # Stored zero vector against unit query also has distance 1.0 and score 0.0.
        l0_hits = self.store.query([1.0, 0.0], n_results=4, filters={"level": 0})
        zero_row = next(h for h in l0_hits if h["chunk_id"] == "zero_vec")
        self.assertEqual(zero_row["distance"], 1.0)
        self.assertEqual(zero_row["score"], 0.0)

        # Non-contiguous $in, $and, $or, range, bool-vs-int, empty match.
        in_hits = self.store.query([1.0, 0.0], n_results=5, filters={"level": {"$in": [0, 3]}})
        self.assertEqual({h["chunk_id"] for h in in_hits}, {"l0_d1", "l3_d2", "zero_vec"})

        and_hits = self.store.query(
            [1.0, 0.0],
            n_results=5,
            filters={"$and": [{"document_id": "d1"}, {"level": {"$gte": 1}}]},
        )
        self.assertEqual([h["chunk_id"] for h in and_hits], ["l1_d1"])

        or_hits = self.store.query(
            [1.0, 0.0],
            n_results=5,
            filters={"$or": [{"tag": "beta"}, {"level": 3}]},
        )
        self.assertEqual({h["chunk_id"] for h in or_hits}, {"l1_d1", "l3_d2"})

        bool_vs_int = self.store.query([1.0, 0.0], n_results=5, filters={"flag": 1})
        self.assertEqual(bool_vs_int, [])

        bool_exact = self.store.query([1.0, 0.0], n_results=5, filters={"flag": True})
        self.assertEqual([h["chunk_id"] for h in bool_exact], ["l0_d1"])

        self.assertEqual(self.store.query([1.0, 0.0], filters={"document_id": "missing"}), [])

        # Unsupported operator ($ne) falls back cleanly to Chroma.
        with patch.object(
            self.store._collection, "query", wraps=self.store._collection.query
        ) as spy:
            fallback_hits = self.store.query(
                [1.0, 0.0], n_results=5, filters={"tag": {"$ne": "zero"}}
            )
            self.assertGreaterEqual(spy.call_count, 1)
        self.assertNotIn("zero_vec", {h["chunk_id"] for h in fallback_hits})

    def test_dense_cache_defensive_copy_and_get_by_ids(self) -> None:
        self.store.insert("c1", "d1", "Hello", [1.0, 0.0], {"level": 0, "tag": "orig"})
        first = self.store.query([1.0, 0.0], n_results=1)
        first[0]["metadata"]["tag"] = "mutated"

        second = self.store.query([1.0, 0.0], n_results=1)
        self.assertEqual(second[0]["metadata"]["tag"], "orig")

        records = self.store.get_by_ids(["c1", "missing"], include_embeddings=True)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["chunk_id"], "c1")
        self.assertEqual(records[0]["text"], "Hello")
        self.assertEqual(records[0]["metadata"]["tag"], "orig")
        self.assertEqual(len(records[0]["embedding"]), 2)
        records[0]["metadata"]["tag"] = "mutated2"
        self.assertEqual(self.store.get_by_ids(["c1"])[0]["metadata"]["tag"], "orig")

    def test_max_level_tracks_int_levels_only(self) -> None:
        self.assertEqual(self.store.max_level(), 0)
        self.store.insert("b", "d1", "Bool level", [1.0, 0.0], {"level": True})
        self.assertEqual(self.store.max_level(), 0)
        self.store.insert("l0", "d1", "Leaf", [1.0, 0.0], {"level": 0})
        self.assertEqual(self.store.max_level(), 0)
        self.store.insert("l4", "d1", "Root", [0.0, 1.0], {"level": 4})
        self.assertEqual(self.store.max_level(), 4)

    def test_recovers_from_stale_hnsw_error_and_reopens_collection(self) -> None:
        from unittest.mock import patch

        from retrieval.hybrid_index import HybridIndex

        self.store.insert("c1", "doc_1", "Hello", [1.0, 0.0], {"level": 0})
        self.store.insert("c2", "doc_2", "World", [0.0, 1.0], {"level": 0})

        stale_exc = RuntimeError("Error creating hnsw segment reader: Nothing found on disk")
        with (
            patch.object(
                self.store._client,
                "get_or_create_collection",
                wraps=self.store._client.get_or_create_collection,
            ) as reopen_spy,
            patch.object(self.store._collection, "get", side_effect=stale_exc),
        ):
            doc_ids = self.store.list_document_ids()

        self.assertEqual(doc_ids, {"doc_1", "doc_2"})
        self.assertEqual(reopen_spy.call_count, 1)

        # HybridIndex.from_store fallback also recovers via store.get_all_records()
        with (
            patch.object(self.store, "_get_dense_snapshot", return_value=None),
            patch.object(
                self.store._client,
                "get_or_create_collection",
                wraps=self.store._client.get_or_create_collection,
            ) as reopen_spy2,
            patch.object(self.store._collection, "get", side_effect=stale_exc),
        ):
            idx = HybridIndex.from_store(self.store)

        self.assertEqual(len(idx.leaf_ids), 2)
        self.assertEqual(reopen_spy2.call_count, 1)

        # Non-stale errors propagate without reopening
        with (
            patch.object(
                self.store._client,
                "get_or_create_collection",
                wraps=self.store._client.get_or_create_collection,
            ) as reopen_spy3,
            patch.object(
                self.store._collection, "get", side_effect=RuntimeError("unrelated failure")
            ),
            self.assertRaises(RuntimeError),
        ):
            self.store.get_all_records()
        self.assertEqual(reopen_spy3.call_count, 0)

        # Closed store rejects operations cleanly
        self.store.close()
        with self.assertRaises(RuntimeError):
            self.store.get_all_records()
        with self.assertRaises(RuntimeError):
            self.store._reopen_collection()

    def test_close_does_not_bump_store_version(self) -> None:
        from indexing.vector_store.chroma_store import store_version

        self.store.insert("c1", "doc_1", "Hello", [1.0, 0.0], {"level": 0})
        ver_after_write = store_version(self.temp_directory.name, self.store.collection_name)

        ro_store = ChromaVectorStore(
            persist_path=self.temp_directory.name, collection_name=self.store.collection_name
        )
        _ = ro_store.list_document_ids()
        ro_store.close()

        self.assertEqual(
            store_version(self.temp_directory.name, self.store.collection_name),
            ver_after_write,
        )

    def test_delete_by_document_id_removes_only_target_and_invalidates_cache(self) -> None:
        self.store.insert_many(
            [
                {
                    "chunk_id": "a_l0",
                    "document_id": "doc_a",
                    "text": "Doc A leaf",
                    "embedding": [1.0, 0.0],
                    "metadata": {"level": 0},
                },
                {
                    "chunk_id": "a_l2",
                    "document_id": "doc_a",
                    "text": "Doc A old root",
                    "embedding": [0.9, 0.1],
                    "metadata": {"level": 2},
                },
                {
                    "chunk_id": "b_l0",
                    "document_id": "doc_b",
                    "text": "Doc B leaf",
                    "embedding": [0.0, 1.0],
                    "metadata": {"level": 0},
                },
            ]
        )
        # Warm dense cache before deleting.
        self.assertEqual(self.store.list_document_ids(), {"doc_a", "doc_b"})
        self.assertEqual(self.store.max_level(), 2)

        self.store.delete_by_document_id("doc_a")

        self.assertEqual(self.store.list_document_ids(), {"doc_b"})
        self.assertEqual(self.store.max_level(), 0)
        self.assertEqual(self.store.query([1.0, 0.0], filters={"document_id": "doc_a"}), [])
        self.assertEqual(
            [r["chunk_id"] for r in self.store.query([0.0, 1.0], n_results=5)],
            ["b_l0"],
        )


if __name__ == "__main__":
    unittest.main()
