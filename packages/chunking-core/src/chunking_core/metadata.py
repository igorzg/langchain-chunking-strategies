"""Metadata enrichment for chunks.

LangChain splitters return text with whatever metadata the splitter happens to
carry — typically just ``source`` — and do not assign stable identifiers,
compute content hashes, record character offsets or count tokens. That metadata
then silently does not survive indexing, because there was nothing to survive.

``MetadataEnricher`` fixes that in one place, applied uniformly after
``split()`` returns. It attaches, to every chunk:

- ``doc_id`` — the source document's filename (stable identity).
- ``chunk_id`` — ``<doc_id>:<index>:<hash12>`` where ``index`` is the chunk's
  position within its document and ``hash12`` is a content fingerprint. It is
  deterministic and idempotent: re-running the same splitter reproduces the
  same IDs, and a change to the chunk content is visible in the trailing hash.
- ``chunk_index`` — 0-based position within the document.
- ``parent_id`` — present and ``null`` for single-level chunking. Parent-child
  linkage (the parent-document strategy) is a strategy-level concern not yet
  wired here; the field exists so callers can populate it without a schema
  change.
- ``strategy`` — the chunking strategy name.
- ``config`` — the strategy's serialisable configuration (chunk size, overlap,
  and any strategy-specific options).
- ``content_hash`` — full SHA-256 of the chunk text, for change detection and
  deduplication.
- ``token_count`` — token count under the embedding model's tokenizer.
- ``start_char`` / ``end_char`` — the chunk's character span in the source
  document, located by finding the chunk text in the source. These are
  **best-effort**: a strategy that rewrites text (header stripping, JSON
  re-serialisation) yields ``-1`` rather than a guessed offset, and the enricher
  records that honestly.
- ``section_hierarchy`` — any ``h1``/``h2``/… heading metadata already on the
  chunk, copied into one dict (the original keys are left untouched).
- ``created_at`` — UTC ISO-8601 timestamp of the enrich call.

Everything is written into ``Document.metadata``, so it flows through indexing
into Qdrant payloads unchanged.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Callable

from langchain_core.documents import Document

from .tokenize import TokenCounter


class MetadataEnricher:
    """Attaches stable identifiers and provenance to chunks after splitting.

    Args:
        strategy: Name of the strategy that produced the chunks.
        config: The strategy's serialisable configuration. Copied (not shared)
            so later mutation cannot affect already-enriched chunks.
        token_counter: Counter for ``token_count``. Defaults to the embedding
            model's tokenizer; inject a deterministic one in tests.
        clock: Returns the ``created_at`` timestamp string for one enrich call.
            Defaults to the current UTC time in ISO-8601; inject in tests.
    """

    def __init__(
        self,
        *,
        strategy: str,
        config: dict[str, Any] | None = None,
        token_counter: TokenCounter | None = None,
        clock: "Callable[[], str] | None" = None,
    ) -> None:
        self.strategy = strategy
        self.config = dict(config or {})
        self._counter = token_counter or TokenCounter()
        self._clock = clock or self._utc_now

    @staticmethod
    def _utc_now() -> str:
        """Current UTC time as an ISO-8601 string."""
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def content_hash(text: str) -> str:
        """Return the SHA-256 hex digest of text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def locate(text: str, haystack: str) -> tuple[int, int]:
        """Locate text in haystack, returning ``(start, end)`` or ``(-1, -1)``.

        Uses ``str.find`` and so returns the first occurrence. It is exact
        (whitespace is not collapsed); strategies that rewrite text will not be
        found and yield ``-1``.
        """
        index = haystack.find(text)
        if index < 0:
            return -1, -1
        return index, index + len(text)

    @staticmethod
    def section_hierarchy(metadata: dict[str, Any]) -> dict[str, Any]:
        """Collect heading metadata (``h1``, ``h2``, …) into one dict."""
        return {
            key: value
            for key, value in metadata.items()
            if key.startswith("h") and key[1:].isdigit()
        }

    def enrich(self, chunks: list[Document], documents: list[Document]) -> list[Document]:
        """Return the chunks with integrity metadata attached.

        Args:
            chunks: Chunks produced by a strategy's ``split``.
            documents: The source documents those chunks were split from, keyed
                by their ``source`` metadata.

        Returns:
            The same chunk objects, mutated in place with new metadata merged
            over their existing metadata (existing keys are preserved).
        """
        docs_by_source = {doc.metadata["source"]: doc for doc in documents}
        counts: defaultdict[str, int] = defaultdict(int)
        created_at = self._clock()

        for chunk in chunks:
            source = chunk.metadata.get("source") or "unknown"
            index = counts[source]
            counts[source] += 1

            doc = docs_by_source.get(source)
            start, end = self.locate(chunk.page_content, doc.page_content) if doc else (-1, -1)

            digest = self.content_hash(chunk.page_content)
            integrity = {
                "doc_id": source,
                "chunk_id": f"{source}:{index:05d}:{digest[:12]}",
                "chunk_index": index,
                "parent_id": None,
                "strategy": self.strategy,
                "config": self.config,
                "content_hash": digest,
                "token_count": self._counter.count(chunk.page_content),
                "start_char": start,
                "end_char": end,
                "section_hierarchy": self.section_hierarchy(chunk.metadata),
                "created_at": created_at,
            }
            chunk.metadata = {**chunk.metadata, **integrity}

        return chunks
