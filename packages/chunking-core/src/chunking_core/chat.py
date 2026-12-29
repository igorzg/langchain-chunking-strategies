"""Chat model seam for generative RAG evaluation.

A small interface for "one prompt in, one reply out" so the answer generator
and the LLM-as-judge share one provider seam. The only implementation talks to
a local Ollama server; anything else (OpenAI, a llama.cpp server, ...) can be
substituted by implementing :class:`ChatModel`.

This is a provider for *running* the evaluation, not a dependency of the
retrieval benchmark itself — nothing in ``chunking_core`` constructs one
unless a caller asks for a generative model.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Callable

DEFAULT_CHAT_MODEL = "qwen2.5:3b"
DEFAULT_BASE_URL = "http://localhost:11434"


class ChatModel(ABC):
    """A chat completion provider: one prompt in, one reply out."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Return the model's reply text for a prompt.

        Args:
            prompt: The full prompt string.

        Returns:
            The reply text.
        """

    def __call__(self, prompt: str) -> str:
        """Alias for :meth:`complete` so a chat model is a ``Callable[[str], str]``."""
        return self.complete(prompt)


class OllamaChat(ChatModel):
    """Chat completion against a local Ollama server (``/api/chat``).

    Args:
        model: Chat model name, e.g. ``qwen2.5:3b``.
        base_url: Ollama endpoint. Falls back to ``OLLAMA_BASE_URL``, then
            :data:`DEFAULT_BASE_URL`.
        timeout: Request timeout in seconds.
        temperature: Sampling temperature. ``0`` for reproducible evaluation.
        retries: Extra attempts after a transport or HTTP error.
        post: HTTP POST function, injectable for tests. Defaults to ``httpx.post``.
    """

    def __init__(
        self,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str | None = None,
        timeout: float = 180.0,
        temperature: float = 0.0,
        retries: int = 2,
        backoff: float = 0.5,
        post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.retries = retries
        self.backoff = backoff
        self._post = post
        self._sleep = sleep or __import__("time").sleep

    def complete(self, prompt: str) -> str:
        """Send one prompt to ``/api/chat`` and return the reply text.

        Retries on transient HTTP/transport errors.

        Raises:
            RuntimeError: If every attempt fails.
        """
        import httpx

        post = self._post or httpx.post
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                response.raise_for_status()
                return response.json()["message"]["content"]
            except (httpx.HTTPError, KeyError, ValueError) as error:
                last_error = error
                if attempt < self.retries:
                    # Bounded exponential backoff: backoff * 2**attempt, capped at 8 s.
                    self._sleep(min(self.backoff * (2 ** attempt), 8.0))
        raise RuntimeError(
            f"Ollama chat failed after {self.retries + 1} attempts: {last_error}"
        ) from last_error


def ollama_model_digest(model: str, base_url: str | None = None) -> str:
    """Return the Ollama digest of ``model``, or "" when unavailable.

    The digest identifies the exact model build (content hash) in a run
    record. Returns "" rather than raising when Ollama is unreachable.
    """
    url = (base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
    try:
        import httpx

        response = httpx.get(f"{url}/api/tags", timeout=5.0)
        response.raise_for_status()
        wanted = model.split(":")[0]
        for entry in response.json().get("models", []):
            if entry.get("name", "").split(":")[0] == wanted:
                return str(entry.get("digest", ""))
    except Exception:
        return ""
    return ""
