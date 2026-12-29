"""Token counting that matches the embedding model actually in use.

The retrieval pipeline embeds with ``nomic-embed-text`` (a BERT model served by
Ollama), but the first version of this repository counted tokens with tiktoken's
``cl100k_base`` — the tokenizer behind OpenAI's ``text-embedding-3-small``. That
is a different tokenizer and it systematically undercounts a BERT model (the same
string is ~13 tokens under nomic vs ~9 under cl100k).

``TokenCounter`` therefore loads the real ``nomic-ai/nomic-embed-text-v1``
tokenizer when it can, and only falls back to ``cl100k_base`` (and then to a
whitespace split) when the real one is unavailable, so the reported token counts
mean what they claim to mean.
"""

from __future__ import annotations

import os
from typing import Callable

NOMIC_TOKENIZER = "nomic-ai/nomic-embed-text-v1"


class TokenCounter:
    """Counts tokens using the embedding model's own tokenizer.

    Loading is lazy and cached. The nomic tokenizer is fetched from the
    Hugging Face hub on first use; if that fails the counter degrades to
    ``cl100k_base`` and reports that fact through :attr:`name`.
    """

    def __init__(self) -> None:
        self._count_fn: Callable[[str], int] | None = None
        self._name: str = ""

    def _load(self) -> None:
        if self._count_fn is not None:
            return

        allow_download = os.environ.get("CHUNKING_ALLOW_TOKENIZER_DOWNLOAD", "1") != "0"
        try:
            if not allow_download:
                raise RuntimeError("tokenizer download disabled by env")
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_pretrained(NOMIC_TOKENIZER)

            def _nomic(text: str) -> int:
                return len(tokenizer.encode(text).ids)

            self._count_fn = _nomic
            self._name = "nomic-embed-text"
            return
        except Exception:
            pass

        try:
            import tiktoken

            encoding = tiktoken.get_encoding("cl100k_base")

            def _cl100k(text: str) -> int:
                return len(encoding.encode(text))

            self._count_fn = _cl100k
            self._name = "cl100k_base (estimate)"
            return
        except Exception:
            pass

        def _words(text: str) -> int:
            return len(text.split())

        self._count_fn = _words
        self._name = "whitespace words (fallback)"

    @property
    def name(self) -> str:
        """Name of the tokenizer in use, for labelling reports."""
        self._load()
        return self._name

    def count(self, text: str) -> int:
        """Return the token count for text under the active tokenizer."""
        self._load()
        assert self._count_fn is not None
        return self._count_fn(text)
