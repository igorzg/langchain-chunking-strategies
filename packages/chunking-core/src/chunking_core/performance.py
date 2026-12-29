"""Performance helpers: batching, caching, bounded parallelism, incremental indexing.

Everything here is opt-in and deterministic by default:

- **Batching** — ``BatchWriter`` writes chunks to a store in configurable
  batches; ``ParallelEmbedder`` embeds texts in batches.
- **Caching** — ``EmbeddingCache`` wraps an ``Embeddings`` and memoises by
  content hash (in memory, optionally persisted to a JSON file), so a repeated
  benchmark run does not re-embed unchanged text.
- **Bounded parallelism** — ``ParallelEmbedder(workers=N)`` uses a small
  thread pool; the default is ``workers=1`` (sequential, deterministic). The
  mandate's caution applies: raise workers only when the embedding server can
  take the concurrent load.
- **Incremental indexing** — ``IncrementalIndexer`` keeps a manifest of
  ``chunk_id -> content_hash`` and writes only new or changed chunks.
- **Streaming ingestion** — ``LazyChunker`` yields chunks document by document
  from a strategy without materialising every chunk first.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def _digest(text: str) -> str:
    """SHA-256 hex digest of a text, used as a cache/manifest key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache(Embeddings):
    """Caches embeddings by content hash.

    Args:
        inner: The embedding model to call on a miss.
        path: Optional JSON file to persist the cache to across runs.
        namespace: Optional prefix for the cache key (e.g. the model name).
    """

    def __init__(
        self,
        inner: Embeddings,
        path: str | Path | None = None,
        namespace: str = "",
    ) -> None:
        self.inner = inner
        self.path = Path(path) if path else None
        self.namespace = namespace
        self._vectors: dict[str, list[float]] = {}
        self.hits = 0
        self.misses = 0
        if self.path and self.path.is_file():
            self._vectors = json.loads(self.path.read_text(encoding="utf-8"))

    def _key(self, text: str) -> str:
        return f"{self.namespace}:{_digest(text)}" if self.namespace else _digest(text)

    def embed_query(self, text: str) -> list[float]:
        """Return the cached vector for ``text``, embedding on a miss."""
        key = self._key(text)
        if key in self._vectors:
            self.hits += 1
            return list(self._vectors[key])
        self.misses += 1
        vector = list(self.inner.embed_query(text))
        self._vectors[key] = vector
        self.save()
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return vectors for all ``texts``, embedding only misses in one batch."""
        keys = [self._key(text) for text in texts]
        missing = [text for text, key in zip(texts, keys) if key not in self._vectors]
        if missing:
            self.misses += len(missing)
            fresh = list(self.inner.embed_documents(missing))
            for text, vector in zip(missing, fresh):
                self._vectors[self._key(text)] = list(vector)
            self.save()
        return [list(self._vectors[key]) for key in keys]

    @property
    def stats(self) -> dict[str, int]:
        """Number of cache hits and misses so far."""
        return {"hits": self.hits, "misses": self.misses}

    def save(self) -> None:
        """Persist the cache to ``path`` when one was given."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._vectors), encoding="utf-8")


class ParallelEmbedder(Embeddings):
    """Embeds texts in batches, optionally across bounded worker threads.

    Args:
        inner: The embedding model to call.
        batch_size: Texts per batch.
        workers: Worker threads. ``1`` (default) runs sequentially and
            deterministically; larger values use a bounded thread pool.
    """

    def __init__(self, inner: Embeddings, batch_size: int = 32, workers: int = 1) -> None:
        self.inner = inner
        self.batch_size = max(1, int(batch_size))
        self.workers = max(1, int(workers))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches, returning vectors in input order."""
        batches = [
            texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)
        ]
        if not batches:
            return []
        if self.workers == 1:
            results = [self.inner.embed_documents(batch) for batch in batches]
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                results = list(pool.map(self.inner.embed_documents, batches))
        return [vector for batch in results for vector in batch]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query with the inner model."""
        return self.inner.embed_query(text)


class BatchWriter:
    """Writes chunks to a store in batches.

    Args:
        store: Anything with an ``add(chunks)`` method (e.g. ``QdrantStore``).
        batch_size: Chunks per store call.
    """

    def __init__(self, store, batch_size: int = 64) -> None:
        self.store = store
        self.batch_size = max(1, int(batch_size))

    def write(self, chunks: list[Document]) -> int:
        """Add chunks in batches; returns how many were written."""
        written = 0
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            self.store.add(batch)
            written += len(batch)
        return written


class IncrementalIndexer:
    """Skips chunks already indexed with the same content hash.

    A manifest (JSON) maps ``chunk_id -> content_hash``. ``sync`` writes only
    new or changed chunks and keeps the manifest up to date.

    Args:
        manifest_path: JSON file holding the manifest. Created on first sync.
    """

    def __init__(self, manifest_path: str | Path) -> None:
        self.path = Path(manifest_path)
        self._manifest: dict[str, str] = {}
        if self.path.is_file():
            self._manifest = json.loads(self.path.read_text(encoding="utf-8"))

    @staticmethod
    def _key(chunk: Document) -> str:
        return str(chunk.metadata.get("chunk_id") or _digest(chunk.page_content))

    @staticmethod
    def _hash(chunk: Document) -> str:
        return str(chunk.metadata.get("content_hash") or _digest(chunk.page_content))

    def sync(self, chunks: Iterable[Document], write: Callable[[list[Document]], None]) -> dict[str, int]:
        """Index only new or changed chunks.

        Args:
            chunks: The current chunks.
            write: Callable that writes a batch of chunks (e.g. ``store.add``).

        Returns:
            Counts: ``{"added": n, "updated": n, "skipped": n}``.
        """
        pending: list[Document] = []
        added = updated = skipped = 0
        for chunk in chunks:
            key, digest = self._key(chunk), self._hash(chunk)
            previous = self._manifest.get(key)
            if previous == digest:
                skipped += 1
                continue
            if previous is None:
                added += 1
            else:
                updated += 1
            pending.append(chunk)

        if pending:
            write(pending)
            for chunk in pending:
                self._manifest[self._key(chunk)] = self._hash(chunk)
        self._save()
        return {"added": added, "updated": updated, "skipped": skipped}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._manifest, indent=2), encoding="utf-8")


class LazyChunker:
    """Streams a strategy's chunks document by document.

    Instead of materialising every chunk before any work, ``stream`` splits one
    document at a time and yields its chunks, so a large corpus does not need
    to sit in memory at once.

    Args:
        strategy: Anything with a ``split(documents)`` method and a ``corpus``
            (a ``ChunkingStrategy``).
    """

    def __init__(self, strategy) -> None:
        self.strategy = strategy

    def stream(self, kinds: list[str] | None = None) -> Iterator[Document]:
        """Yield chunks one document at a time."""
        for document in self.strategy.corpus.load(kinds=kinds):
            for chunk in self.strategy.split([document]):
                yield chunk
