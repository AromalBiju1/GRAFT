"""Exercise the CI cache probe against a temporary persistent Chroma store."""

from pathlib import Path

import chromadb
import pytest

from scripts.check_sample_cache import is_usable


def test_sample_cache(tmp_path: Path) -> None:
    path = tmp_path / "chroma"
    assert not is_usable(path, "sample", 2)
    client = chromadb.PersistentClient(path=str(path))
    collection = client.create_collection("sample")
    assert not is_usable(path, "sample", 2)
    collection.add(ids=["leaf"], embeddings=[1.0, 0.5])
    assert is_usable(path, "sample", 2)
    with pytest.raises(chromadb.errors.NotFoundError):
        is_usable(path, "other", 2)


def test_corrupted_sample_cache(tmp_path: Path) -> None:
    (tmp_path / "chroma.sqlite3").write_bytes(b"invalid database" * 1024)
    with pytest.raises(chromadb.errors.InternalError):
        is_usable(tmp_path, "sample", 2)
