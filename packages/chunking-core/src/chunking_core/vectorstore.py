"""Vector store adapters for the end-to-end modes.

``VectorStore`` is the seam a strategy indexes into, so swapping Qdrant
for another backend means writing one new adapter and leaving the strategies
untouched. ``QdrantStore`` is the implementation this repository uses.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

DEFAULT_URL = "http://localhost:6333"
"""Qdrant endpoint used when ``QDRANT_URL`` is unset."""

DEFAULT_PREFIX = "chunking"
"""Collection prefix used when ``QDRANT_COLLECTION_PREFIX`` is unset."""


class VectorStore(ABC):
    """The storage seam a chunking strategy indexes into.

    Implementations only need to cover the three operations the pipeline
    performs: write chunks, hand back a retriever, and remove the collection.
    """

    @abstractmethod
    def add(self, chunks: list[Document]) -> None:
        """Write chunks into the store.

        Args:
            chunks: Documents to embed and index.
        """

    @abstractmethod
    def retriever(self, k: int) -> BaseRetriever:
        """Return a retriever over the stored chunks.

        Args:
            k: How many chunks to return per query.

        Returns:
            A LangChain retriever accepting ``invoke(question)``.
        """

    @abstractmethod
    def drop(self) -> None:
        """Remove the collection and everything in it."""


class QdrantStore(VectorStore):
    """A Qdrant collection holding one strategy's chunks.

    Constructing a store connects to Qdrant and ensures the collection exists,
    creating it with the right vector size when it does not. That means the
    constructor performs network I/O and requires a reachable server.

    Args:
        embeddings: Embedding model used to write and query vectors.
        collection: Collection name.
        url: Qdrant endpoint. Falls back to ``QDRANT_URL``, then
            ``DEFAULT_URL``.
        reset: When true, delete an existing collection first so every run
            starts from an empty index.

    Raises:
        ConnectionError: If Qdrant cannot be reached, raised by the underlying
            client during construction.
    """

    def __init__(
        self,
        embeddings: Embeddings,
        collection: str,
        url: str | None = None,
        reset: bool = True,
    ) -> None:
        from langchain_qdrant import QdrantVectorStore

        self.embeddings = embeddings
        self.collection = collection
        self.url = url or os.environ.get("QDRANT_URL", DEFAULT_URL)
        self._client = QdrantClient(url=self.url)
        self._prepare(reset)
        self._store = QdrantVectorStore(
            client=self._client, collection_name=collection, embedding=embeddings
        )

    @staticmethod
    def collection_name(strategy: str, prefix: str | None = None) -> str:
        """Derive a collection name for a strategy.

        Args:
            strategy: Strategy identifier, used as the suffix.
            prefix: Prefix override. Falls back to
                ``QDRANT_COLLECTION_PREFIX``, then ``DEFAULT_PREFIX``.

        Returns:
            The collection name, for example ``chunking-strategy-02-recursive``.
        """
        prefix = prefix or os.environ.get("QDRANT_COLLECTION_PREFIX", DEFAULT_PREFIX)
        return f"{prefix}-{strategy}"

    def _prepare(self, reset: bool) -> None:
        """Ensure the collection exists, optionally starting from scratch.

        Args:
            reset: Delete an existing collection before checking again.

        Notes:
            The vector size is discovered by embedding a probe string rather
            than configured, so the collection always matches the model.
        """
        if reset and self._client.collection_exists(self.collection):
            self._client.delete_collection(self.collection)
        if not self._client.collection_exists(self.collection):
            probe = self.embeddings.embed_query("dimension probe")
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=len(probe), distance=Distance.COSINE),
            )

    @property
    def client(self) -> QdrantClient:
        """The raw Qdrant client, for operations outside this adapter."""
        return self._client

    @property
    def vector_store(self):
        """The underlying LangChain vector store.

        Needed by retrievers that take a vector store rather than a retriever,
        such as ``ParentDocumentRetriever``.
        """
        return self._store

    def add(self, chunks: list[Document]) -> None:
        """Embed and index the chunks.

        Args:
            chunks: Documents to index.
        """
        self._store.add_documents(chunks)

    def retriever(self, k: int) -> BaseRetriever:
        """Return a similarity retriever over the collection.

        Args:
            k: How many chunks to return per query.

        Returns:
            A retriever accepting ``invoke(question)``.
        """
        return self._store.as_retriever(search_kwargs={"k": k})

    def drop(self) -> None:
        """Delete the collection."""
        self._client.delete_collection(self.collection)

    def stats(self) -> dict[str, int]:
        """Return storage statistics for the collection.

        Returns:
            ``points`` (stored points) and ``vector_bytes`` — an estimate of
            vector storage, ``points * dimension * 4``. The byte figure is an
            estimate, not a disk measurement.
        """
        info = self._client.get_collection(self.collection)
        points = int(info.points_count or 0)

        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        if size is None and isinstance(vectors, dict):
            first = next(iter(vectors.values()), None)
            size = getattr(first, "size", None)

        return {"points": points, "vector_bytes": points * int(size or 0) * 4}