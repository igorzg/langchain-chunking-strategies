"""Embedding providers for the index and retrieve modes.

``EmbeddingProvider`` is the seam between the strategies and whatever
serves vectors. Only the index and retrieve modes need one; the chunking-only
modes run without any service.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings

DEFAULT_MODEL = "nomic-embed-text"
"""Model used when ``EMBED_MODEL`` is unset."""

DEFAULT_BASE_URL = "http://localhost:11434"
"""Ollama endpoint used when ``OLLAMA_BASE_URL`` is unset."""

DEFAULT_TIMEOUT = 120.0
"""Embedding request timeout in seconds when ``EMBED_TIMEOUT`` is unset."""


class EmbeddingProvider(ABC):
    """Supplies the embedding model used to index and query chunks."""

    @abstractmethod
    def embeddings(self) -> Embeddings:
        """Return the underlying LangChain embeddings object.

        Returns:
            An object satisfying the ``langchain_core`` ``Embeddings``
            protocol, ready to hand to a vector store.
        """


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embeddings served by a local Ollama instance.

    Args:
        model: Model name. Falls back to ``EMBED_MODEL``, then
            ``DEFAULT_MODEL``.
        base_url: Ollama endpoint. Falls back to ``OLLAMA_BASE_URL``, then
            ``DEFAULT_BASE_URL``.
        timeout: Request timeout in seconds. Falls back to ``EMBED_TIMEOUT``,
            then ``DEFAULT_TIMEOUT``. Without it an unreachable Ollama can
            hang far longer than the chat client's timeout.
        cache: When true, wrap the model in an ``EmbeddingCache`` so repeated
            runs do not re-embed unchanged text.
        cache_path: Optional JSON file to persist the cache to.
    """

    kind = "ollama"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        cache: bool = False,
        cache_path: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("EMBED_MODEL", DEFAULT_MODEL)
        self.base_url = base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
        self.timeout = float(
            timeout
            if timeout is not None
            else os.environ.get("EMBED_TIMEOUT", DEFAULT_TIMEOUT)
        )
        self.cache = cache
        self.cache_path = cache_path

    def embeddings(self) -> Embeddings:
        """Build the Ollama embeddings object.

        Returns:
            A configured ``OllamaEmbeddings`` instance, wrapped in an
            ``EmbeddingCache`` when ``cache`` is set. The import is deferred
            so chunking-only runs do not require ``langchain-ollama``.
        """
        from langchain_ollama import OllamaEmbeddings

        embeddings: Embeddings = OllamaEmbeddings(
            model=self.model,
            base_url=self.base_url,
            client_kwargs={"timeout": self.timeout},
        )
        if self.cache:
            from .performance import EmbeddingCache

            embeddings = EmbeddingCache(
                embeddings, path=self.cache_path, namespace=self.model
            )
        return embeddings