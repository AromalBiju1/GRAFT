"""End-to-end indexing pipeline: text -> chunks -> tree -> vector store.

This is the "head" of GRAFT: the single place documents are turned into a
queryable tree. It is runnable without any external LLM call so indexing can
be smoke-tested in CI, and it shares the real embedder from :mod:`embeddings`
with the query side so stored vectors and query vectors can never disagree on
dimensionality.

The tree construction and persistence are the tested implementations in
:mod:`indexing.builder` and :mod:`indexing.store`; this module is the
orchestration that binds them to the configured embedder and collection, not a
second copy of them.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from config import settings
from embeddings import collection_name as default_collection_name
from embeddings import embed_text
from indexing.builder import build_tree
from indexing.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_CLUSTER_SIZE,
)
from indexing.tree_node import TreeNode

__all__ = [
    "ensure_leaf_collection",
    "existing_document_ids",
    "index_document",
    "main",
    "persist_tree_nodes",
    "verify_tree_invariants",
]

logger = logging.getLogger(__name__)


def verify_tree_invariants(nodes: Sequence[TreeNode]) -> None:
    """Validate single-root and parent/child referential integrity per document tree."""
    if not nodes:
        return
    by_doc: dict[str, list[TreeNode]] = {}
    for node in nodes:
        doc_id = str((node.metadata or {}).get("document_id") or "__default__")
        by_doc.setdefault(doc_id, []).append(node)

    for doc_id, doc_nodes in by_doc.items():
        node_ids: set[str] = set()
        for node in doc_nodes:
            if node.node_id in node_ids:
                raise ValueError(f"Duplicate node_id {node.node_id!r} in document {doc_id!r}")
            node_ids.add(node.node_id)

        roots = [n for n in doc_nodes if not n.parent_id]
        if len(roots) != 1:
            root_ids = [n.node_id for n in roots]
            raise ValueError(
                f"Expected exactly 1 root for document {doc_id!r}, found {len(roots)}: {root_ids}"
            )

        for node in doc_nodes:
            if node.parent_id and node.parent_id not in node_ids:
                raise ValueError(
                    f"Orphan parent_id {node.parent_id!r} on node {node.node_id!r} "
                    f"in document {doc_id!r}"
                )
            for child_id in node.child_ids:
                if child_id not in node_ids:
                    raise ValueError(
                        f"Orphan child_id {child_id!r} on node {node.node_id!r} "
                        f"in document {doc_id!r}"
                    )


def index_document(
    text: str,
    *,
    document_id: str,
    source: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
    embedding_fn: Callable[[str], Any] | None = None,
    llm_client: Any | None = None,
    replace: bool = True,
) -> list[TreeNode]:
    """Chunk, build the tree, embed nodes, and persist to Chroma.

    Uses the same embedder as the query side (:func:`embeddings.embed_text`)
    so indexed and query vectors share a dimension.

    Args:
        text: raw document text.
        document_id: unique source document identifier.
        source: provenance recorded in node metadata.
        chunk_size / chunk_overlap: ``cl100k_base`` **tokens**, not words.
        cluster_size: minimum group size for tree clustering.
        persist_path: Chroma location; defaults to ``settings.chroma_path``.
        collection_name: Chroma collection; defaults to the embedder-qualified
            name from :func:`embeddings.collection_name`.
        embedding_fn: override the embedder (tests, custom models).
        llm_client: override the summariser.
        replace: when ``True`` (default), delete stale nodes for
            *document_id* before persisting so re-indexes leave zero orphans.

    Returns:
        The created tree nodes, leaves at level 0 and a single root on top.
    """
    nodes = build_tree(
        text,
        document_id=document_id,
        source=source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        cluster_size=cluster_size,
        embedding_fn=embedding_fn or embed_text,
        llm_client=llm_client,
    )
    verify_tree_invariants(nodes)
    persist_tree_nodes(
        nodes,
        persist_path=persist_path,
        collection_name=collection_name,
        replace=replace,
    )
    return nodes


def persist_tree_nodes(
    nodes: list[TreeNode],
    *,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
    persist_leaves: bool = True,
    replace: bool = False,
) -> None:
    """Upsert *nodes* into the configured Chroma collection (and leaves-only companion).

    Raises:
        RuntimeError: if chromadb / the vector store is unavailable. Indexing
            that silently succeeds without persisting would produce a tree that
            retrieval can never see, so this fails loudly instead.
    """
    from embeddings import leaf_collection_name
    from indexing.store import persist_tree_nodes as _persist

    # Imported lazily: `vector_store` re-exports from `indexing.vector_store`,
    # so importing it at module scope closes the cycle
    # indexing -> pipeline -> vector_store -> indexing.
    from vector_store import ChromaVectorStore

    resolved_path = Path(persist_path) if persist_path else settings.chroma_path
    target_collection = collection_name or default_collection_name()

    # Cached store: opening a collection per document was pure overhead during
    # a bulk index. Never closed here -- it is shared.
    store = ChromaVectorStore.shared(
        persist_path=resolved_path,
        collection_name=target_collection,
    )
    _persist(nodes, store, replace=replace)

    if persist_leaves:
        leaf_nodes = [n for n in nodes if n.is_leaf]
        leaf_col = (
            f"{collection_name}_leaves" if collection_name is not None else leaf_collection_name()
        )
        if leaf_nodes:
            leaf_store = ChromaVectorStore.shared(
                persist_path=resolved_path,
                collection_name=leaf_col,
            )
            _persist(leaf_nodes, leaf_store, replace=replace)
        elif replace and nodes:
            leaf_store = ChromaVectorStore.shared(
                persist_path=resolved_path,
                collection_name=leaf_col,
            )
            doc_ids = {
                str((n.metadata or {}).get("document_id") or "")
                for n in nodes
                if (n.metadata or {}).get("document_id")
            }
            for doc_id in sorted(doc_ids):
                leaf_store.delete_by_document_id(doc_id)


def existing_document_ids(
    *,
    persist_path: Path | str | None = None,
    collection_name: str | None = None,
) -> set[str]:
    """Return distinct ``document_id`` values already persisted in Chroma."""
    from vector_store import ChromaVectorStore

    store = ChromaVectorStore.shared(
        persist_path=Path(persist_path) if persist_path else settings.chroma_path,
        collection_name=collection_name or default_collection_name(),
    )
    return store.list_document_ids()


def ensure_leaf_collection(
    *,
    persist_path: Path | str | None = None,
    source_collection_name: str | None = None,
    target_leaf_collection_name: str | None = None,
) -> str:
    """Populate the leaves-only collection from level-0 nodes if it is currently empty."""
    from embeddings import leaf_collection_name
    from vector_store import ChromaVectorStore

    resolved_path = Path(persist_path) if persist_path else settings.chroma_path
    src_name = source_collection_name or default_collection_name()
    dst_name = target_leaf_collection_name or leaf_collection_name()

    dst_store = ChromaVectorStore.shared(persist_path=resolved_path, collection_name=dst_name)
    if dst_store._collection.count() > 0:
        return dst_name

    src_store = ChromaVectorStore.shared(persist_path=resolved_path, collection_name=src_name)
    raw = src_store._collection.get(
        where={"level": 0},
        include=["documents", "embeddings", "metadatas"],
    )
    ids = raw.get("ids") or []
    if not ids:
        return dst_name

    documents = raw.get("documents")
    embeddings = raw.get("embeddings")
    metadatas = raw.get("metadatas")
    records = [
        {
            "chunk_id": cid,
            "document_id": (meta or {}).get("document_id", ""),
            "text": doc or "",
            "embedding": [float(x) for x in emb],
            "metadata": dict(meta or {}),
        }
        for cid, doc, emb, meta in zip(
            ids,
            documents if documents is not None else [],
            embeddings if embeddings is not None else [],
            metadatas if metadatas is not None else [],
            strict=False,
        )
    ]
    dst_store.insert_many(records)
    return dst_name


def main() -> None:  # pragma: no cover
    from logging_config import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(description="GRAFT indexing pipeline")
    parser.add_argument("input", help="Path to a text/PDF file or '-' for stdin")
    parser.add_argument("--document-id", default="doc_001")
    parser.add_argument("--source", default=None)
    args = parser.parse_args()

    if args.input == "-":
        import sys

        text = sys.stdin.read()
    else:
        text = Path(args.input).read_text(encoding="utf-8", errors="ignore")

    nodes = index_document(text, document_id=args.document_id, source=args.source)
    roots = [n for n in nodes if n.parent_id is None and n.level > 0]
    print(f"Indexed {len(nodes)} nodes for document {args.document_id}")
    leaf_count = sum(1 for n in nodes if n.level == 0)
    print(f"  leaves: {leaf_count}  root: {roots[0].node_id if roots else 'none'}")
    for n in nodes[:5]:
        print(f"  L{n.level} {n.node_id}: {n.text[:80]!r}")


if __name__ == "__main__":  # pragma: no cover
    main()
