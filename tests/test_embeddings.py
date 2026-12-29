"""Unit tests for the embedding provider seam."""

import pytest

from chunking_core import EmbeddingProvider, OllamaEmbeddingProvider
from chunking_core.embeddings import DEFAULT_BASE_URL, DEFAULT_MODEL


def test_embedding_provider_is_abstract():
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]


def test_ollama_provider_defaults(monkeypatch):
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    provider = OllamaEmbeddingProvider()
    assert provider.model == DEFAULT_MODEL
    assert provider.base_url == DEFAULT_BASE_URL


def test_ollama_provider_reads_environment(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "custom-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example:1234")
    provider = OllamaEmbeddingProvider()
    assert provider.model == "custom-model"
    assert provider.base_url == "http://example:1234"


def test_ollama_provider_explicit_arguments_beat_environment(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "custom-model")
    provider = OllamaEmbeddingProvider(model="explicit", base_url="http://explicit:1234")
    assert provider.model == "explicit"
    assert provider.base_url == "http://explicit:1234"


def test_embeddings_returns_a_langchain_embedding_object():
    provider = OllamaEmbeddingProvider(model="nomic-embed-text")
    embeddings = provider.embeddings()
    assert hasattr(embeddings, "embed_query")
    assert hasattr(embeddings, "embed_documents")
