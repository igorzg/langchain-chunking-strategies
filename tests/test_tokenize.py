"""Unit tests for TokenCounter, including its deterministic fallback."""

import sys

from chunking_core import TokenCounter


def test_falls_back_to_whitespace_when_tokenizers_are_unavailable(monkeypatch):
    # Setting a module entry to None makes ``import name`` raise ImportError.
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    counter = TokenCounter()
    assert counter.name == "whitespace words (fallback)"
    assert counter.count("one two three") == 3
    assert counter.count("") == 0


def test_fallback_is_cached(monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    counter = TokenCounter()
    first = counter.count("a b")
    second = counter.count("a b c d")
    assert first == 2
    assert second == 4
    # name triggers the same lazy load and stays stable
    assert counter.name == "whitespace words (fallback)"


def test_count_returns_positive_for_real_text(monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    counter = TokenCounter()
    assert counter.count("hello world") > 0


def test_download_can_be_disabled_by_env(monkeypatch):
    monkeypatch.setenv("CHUNKING_ALLOW_TOKENIZER_DOWNLOAD", "0")
    counter = TokenCounter()
    assert counter.name == "cl100k_base (estimate)"
    assert counter.count("one two") > 0
