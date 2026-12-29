"""Unit tests for the performance helpers."""

import json

import pytest
from langchain_core.documents import Document

from chunking_core import (
    BatchWriter,
    EmbeddingCache,
    IncrementalIndexer,
    LazyChunker,
    ParallelEmbedder,
    Settings,
)


class DeterministicEmbeddings:
    """Fake embeddings: one vector keyed by text length; counts calls."""

    def __init__(self):
        self.calls = 0
        self.doc_calls = 0

    def embed_query(self, text):
        self.calls += 1
        return [float(len(text)), 1.0]

    def embed_documents(self, texts):
        self.doc_calls += 1
        return [[float(len(text)), 1.0] for text in texts]


def test_embedding_cache_avoids_reembedding(tmp_path):
    inner = DeterministicEmbeddings()
    cache = EmbeddingCache(inner, path=tmp_path / "cache.json", namespace="m")

    first = cache.embed_documents(["a", "bb"])
    second = cache.embed_documents(["a", "bb"])
    assert first == second
    assert inner.doc_calls == 1  # second call was a cache hit
    assert cache.stats == {"hits": 0, "misses": 2}

    # a new text triggers one more batch
    cache.embed_documents(["a", "ccc"])
    assert inner.doc_calls == 2
    assert cache.stats["misses"] == 3


def test_embedding_cache_persists_and_reloads(tmp_path):
    path = tmp_path / "cache.json"
    EmbeddingCache(DeterministicEmbeddings(), path=path).embed_documents(["x"])
    assert path.is_file()

    inner = DeterministicEmbeddings()
    reloaded = EmbeddingCache(inner, path=path)
    assert reloaded.embed_documents(["x"]) == [[1.0, 1.0]]
    assert inner.doc_calls == 0  # served from the persisted cache


def test_embedding_cache_query_path():
    inner = DeterministicEmbeddings()
    cache = EmbeddingCache(inner, namespace="m")
    assert cache.embed_query("hi") == [2.0, 1.0]
    assert cache.embed_query("hi") == [2.0, 1.0]
    assert inner.calls == 1


def test_parallel_embedder_preserves_order():
    inner = DeterministicEmbeddings()
    texts = [f"t{i}" for i in range(5)]
    sequential = ParallelEmbedder(inner, batch_size=2, workers=1).embed_documents(texts)
    parallel = ParallelEmbedder(inner, batch_size=2, workers=2).embed_documents(texts)
    assert sequential == parallel
    assert [v[0] for v in sequential] == [2.0, 2.0, 2.0, 2.0, 2.0]


def test_parallel_embedder_empty_list():
    assert ParallelEmbedder(DeterministicEmbeddings()).embed_documents([]) == []


class FakeStore:
    def __init__(self):
        self.batches = []

    def add(self, chunks):
        self.batches.append(list(chunks))


def test_batch_writer_splits_into_batches():
    store = FakeStore()
    chunks = [Document(page_content=str(i)) for i in range(5)]
    written = BatchWriter(store, batch_size=2).write(chunks)
    assert written == 5
    assert [len(batch) for batch in store.batches] == [2, 2, 1]


def test_incremental_indexer_skips_unchanged(tmp_path):
    manifest = tmp_path / "manifest.json"
    chunks = [
        Document(page_content="one", metadata={"chunk_id": "c1", "content_hash": "h1"}),
        Document(page_content="two", metadata={"chunk_id": "c2", "content_hash": "h2"}),
    ]
    write = FakeStore()
    first = IncrementalIndexer(manifest).sync(chunks, write.add)
    assert first == {"added": 2, "updated": 0, "skipped": 0}
    assert len(write.batches) == 1

    # second sync: unchanged -> nothing written
    second = IncrementalIndexer(manifest).sync(chunks, write.add)
    assert second == {"added": 0, "updated": 0, "skipped": 2}
    assert len(write.batches) == 1

    # change one chunk's hash -> only that one is written
    chunks[1].metadata["content_hash"] = "h2b"
    third = IncrementalIndexer(manifest).sync(chunks, write.add)
    assert third == {"added": 0, "updated": 1, "skipped": 1}
    assert len(write.batches) == 2
    assert write.batches[-1][0].metadata["chunk_id"] == "c2"
    assert json.loads(manifest.read_text()) == {"c1": "h1", "c2": "h2b"}


def test_incremental_indexer_hashes_content_when_metadata_absent(tmp_path):
    manifest = tmp_path / "m.json"
    write = FakeStore()
    chunks = [Document(page_content="no ids here")]
    first = IncrementalIndexer(manifest).sync(chunks, write.add)
    second = IncrementalIndexer(manifest).sync(chunks, write.add)
    assert first["added"] == 1 and second["skipped"] == 1


def test_lazy_chunker_streams_document_by_document(tmp_path):
    from chunking_core import ChunkingStrategy

    class TwoChunkStrategy(ChunkingStrategy):
        name = "s"
        title = "t"
        description = "d"
        default_kinds = ("markdown",)

        def split(self, documents):
            return [Document(page_content=d.page_content[:1], metadata={"source": "x"}) for d in documents]

    import json

    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "handbook.md").write_text("hello", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"name": "t", "version": "1", "kinds": {"handbook.md": "markdown"}}),
        encoding="utf-8",
    )
    (tmp_path / "queries.json").write_text(json.dumps({"queries": []}), encoding="utf-8")
    strategy = TwoChunkStrategy(Settings(dataset=str(tmp_path), kinds=["markdown"]))
    chunks = list(LazyChunker(strategy).stream(kinds=["markdown"]))
    assert len(chunks) == 1
    assert chunks[0].page_content == "h"


def test_embedding_provider_timeout_and_cache_wiring(monkeypatch):
    from chunking_core import OllamaEmbeddingProvider

    monkeypatch.setenv("EMBED_TIMEOUT", "7.5")
    provider = OllamaEmbeddingProvider()
    assert provider.timeout == 7.5
    assert provider.cache is False

    explicit = OllamaEmbeddingProvider(timeout=3.0, cache=True, cache_path="/tmp/c.json")
    assert explicit.timeout == 3.0
    assert explicit.cache is True
