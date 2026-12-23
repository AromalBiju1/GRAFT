"""Probe a restored CI store in a separate process so failed clients release their files."""

import sys
from pathlib import Path

import chromadb


def is_usable(path: Path, collection: str, dim: int) -> bool:
    if not path.is_dir():
        return False
    client = chromadb.PersistentClient(path=str(path))
    stored = client.get_collection(collection)
    if stored.count() == 0:
        return False
    # A count alone can succeed even if the vector index is unreadable.
    result = stored.query(query_embeddings=[1.0] * dim, n_results=1, include=[])
    return bool(result["ids"][0])


if __name__ == "__main__":
    raise SystemExit(0 if is_usable(Path(".graft/chroma"), sys.argv[1], int(sys.argv[2])) else 1)
