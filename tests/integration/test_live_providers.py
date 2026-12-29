"""Integration tests against the live Qdrant and Ollama services.

Excluded from the default offline run by ``addopts = -m 'not integration'`` in
the root ``pyproject.toml``. Run them explicitly::

    uv run pytest -m integration -q          # or: make test-integration

Every test skips when the service it needs is unreachable, so the run is safe
on a machine with Docker down. Each test uses its own throwaway collection and
drops it afterwards.
"""

from __future__ import annotations

import os
import uuid

import httpx
import pytest
from langchain_core.documents import Document

from chunking_core import (
    Corpus,
    OllamaChat,
    OllamaEmbeddingProvider,
    QdrantStore,
    Settings,
)
from strategy_02_recursive.strategy import RecursiveStrategy

pytestmark = pytest.mark.integration

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
QDRANT = os.environ.get("QDRANT_URL", "http://localhost:6333").rstrip("/")


def _ollama_up() -> bool:
    try:
        return httpx.get(f"{OLLAMA}/api/tags", timeout=2.0).status_code == 200
    except Exception:
        return False


def _qdrant_up() -> bool:
    try:
        return httpx.get(f"{QDRANT}/healthz", timeout=2.0).status_code == 200
    except Exception:
        return False


def _has_chat_model(name: str) -> bool:
    try:
        models = httpx.get(f"{OLLAMA}/api/tags", timeout=2.0).json().get("models", [])
        wanted = name.split(":")[0]
        return any(entry.get("name", "").split(":")[0] == wanted for entry in models)
    except Exception:
        return False


def _collection() -> str:
    return f"itest-{uuid.uuid4().hex[:10]}"


requires_ollama = pytest.mark.skipif(not _ollama_up(), reason="Ollama not reachable")
requires_qdrant = pytest.mark.skipif(not _qdrant_up(), reason="Qdrant not reachable")
requires_both = pytest.mark.skipif(
    not (_ollama_up() and _qdrant_up()), reason="Qdrant and Ollama not reachable"
)
requires_chat = pytest.mark.skipif(
    not (_ollama_up() and _has_chat_model("qwen2.5:3b")),
    reason="qwen2.5:3b chat model not pulled",
)


@requires_ollama
def test_ollama_embeddings_return_vectors():
    embeddings = OllamaEmbeddingProvider().embeddings()
    single = embeddings.embed_query("Invoices are due fourteen days after issuance.")
    batch = embeddings.embed_documents(["first text", "second text"])

    assert isinstance(single, list) and len(single) > 0
    assert all(isinstance(value, float) for value in single[:5])
    assert len(batch) == 2
    assert len(batch[0]) == len(single)


@requires_both
def test_qdrant_store_roundtrip():
    collection = _collection()
    store = QdrantStore(OllamaEmbeddingProvider().embeddings(), collection, reset=True)
    try:
        store.add(
            [
                Document(
                    page_content="Invoices are due fourteen days after issuance.",
                    metadata={"chunk_id": "c1", "source": "handbook.md"},
                )
            ]
        )
        assert store.stats()["points"] == 1
        hits = store.retriever(1).invoke("When are invoices due?")
        assert hits
        assert "fourteen days" in hits[0].page_content
        assert hits[0].metadata.get("chunk_id") == "c1"
    finally:
        store.drop()


@requires_both
def test_recursive_strategy_end_to_end():
    collection = _collection()
    strategy = RecursiveStrategy(
        Settings(kinds=["markdown"], split="test", k=5, collection=collection, reset=True)
    )
    chunks = strategy.chunk()
    assert chunks
    assert chunks[0].metadata["chunk_id"]

    pipeline = strategy.build_pipeline()
    pipeline.index(chunks)
    try:
        metrics = pipeline.score(kinds=["markdown"], split="test", k=5)
        assert metrics is not None
        assert metrics.queries > 0
        assert 0.0 <= metrics.hit_rate <= 1.0
        assert 0.0 <= metrics.mrr <= 1.0
    finally:
        pipeline.store.drop()


@requires_both
def test_metadata_survives_indexing_into_qdrant():
    collection = _collection()
    strategy = RecursiveStrategy(
        Settings(kinds=["markdown"], split="test", k=5, collection=collection, reset=True)
    )
    chunks = strategy.chunk()
    pipeline = strategy.build_pipeline()
    pipeline.index(chunks)
    try:
        hits = pipeline.store.retriever(1).invoke("When are invoices due?")
        assert hits
        metadata = hits[0].metadata
        assert metadata.get("chunk_id")
        assert metadata.get("content_hash")
        assert metadata.get("token_count", 0) > 0
    finally:
        pipeline.store.drop()


@requires_both
def test_corpus_is_readable():
    documents = Corpus().load()
    assert len(documents) == 8
    assert {doc.metadata["kind"] for doc in documents} == {
        "markdown", "python", "html", "json", "prose", "longform", "pdf", "guide",
    }


@requires_chat
def test_ollama_chat_completes():
    reply = OllamaChat(model="qwen2.5:3b", timeout=120.0).complete(
        "Reply with the single word: ok"
    )
    assert reply.strip()


@requires_ollama
def test_parallel_embedding_equals_sequential():
    from chunking_core import ParallelEmbedder

    base = OllamaEmbeddingProvider().embeddings()
    texts = ["Invoices are due fourteen days after issuance.", "Refunds take five business days."]
    sequential = ParallelEmbedder(base, batch_size=1, workers=1).embed_documents(texts)
    parallel = ParallelEmbedder(base, batch_size=1, workers=2).embed_documents(texts)
    assert sequential == parallel
