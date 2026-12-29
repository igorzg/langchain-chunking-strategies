"""Unit tests for the vector store seam (offline parts)."""

import pytest

from chunking_core import VectorStore
from chunking_core.vectorstore import DEFAULT_PREFIX, DEFAULT_URL, QdrantStore


def test_vector_store_is_abstract():
    with pytest.raises(TypeError):
        VectorStore()  # type: ignore[abstract]


def test_module_defaults():
    assert DEFAULT_PREFIX == "chunking"
    assert DEFAULT_URL == "http://localhost:6333"


def test_collection_name_default(monkeypatch):
    monkeypatch.delenv("QDRANT_COLLECTION_PREFIX", raising=False)
    assert QdrantStore.collection_name("strategy-02-recursive") == (
        "chunking-strategy-02-recursive"
    )


def test_collection_name_reads_environment(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", "eval")
    assert QdrantStore.collection_name("demo") == "eval-demo"


def test_collection_name_explicit_prefix_wins(monkeypatch):
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", "eval")
    assert QdrantStore.collection_name("demo", prefix="explicit") == "explicit-demo"
