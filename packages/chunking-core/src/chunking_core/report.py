"""Chunk statistics and console reporting.

``ChunkReporter`` turns chunks into the size profile printed by every
example, and retrieval metrics into the score block. Token counts use
``cl100k_base``, the encoding behind ``text-embedding-3-small``.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from langchain_core.documents import Document

from .evaluate import RetrievalMetrics


@dataclass(frozen=True)
class ChunkStats:
    """Size profile of a set of chunks.

    Attributes:
        count: Number of chunks.
        chars_min: Smallest chunk, in characters.
        chars_median: Median chunk size, in characters.
        chars_max: Largest chunk, in characters.
        tokens_median: Median chunk size, in tokens.
        tokens_max: Largest chunk, in tokens.
    """

    count: int
    chars_min: int
    chars_median: int
    chars_max: int
    tokens_median: int
    tokens_max: int


class ChunkReporter:
    """Prints chunk statistics and retrieval metrics to the console."""

    def __init__(self) -> None:
        """Initialise the reporter with no tokenizer loaded yet."""
        self._encoding = None

    def _tokenizer(self):
        """Return the shared tokenizer, loading it on first use.

        Returns:
            The ``cl100k_base`` encoding.
        """
        if self._encoding is None:
            import tiktoken

            self._encoding = tiktoken.get_encoding("cl100k_base")
        return self._encoding

    def count_tokens(self, text: str) -> int:
        """Count tokens in text.

        Args:
            text: Text to measure.

        Returns:
            The token count under ``cl100k_base``.
        """
        return len(self._tokenizer().encode(text))

    def stats(self, chunks: list[Document]) -> ChunkStats:
        """Measure a set of chunks.

        Args:
            chunks: Chunks to measure.

        Returns:
            The size profile. An empty list yields zeroes.
        """
        chars = [len(chunk.page_content) for chunk in chunks]
        tokens = [self.count_tokens(chunk.page_content) for chunk in chunks]
        return ChunkStats(
            count=len(chunks),
            chars_min=min(chars) if chars else 0,
            chars_median=int(statistics.median(chars)) if chars else 0,
            chars_max=max(chars) if chars else 0,
            tokens_median=int(statistics.median(tokens)) if tokens else 0,
            tokens_max=max(tokens) if tokens else 0,
        )

    def print_chunks(self, title: str, chunks: list[Document], show: int = 3) -> None:
        """Print the size profile and a preview of the first chunks.

        Args:
            title: Heading for the report.
            chunks: Chunks to report on.
            show: How many chunks to preview in full.
        """
        stats = self.stats(chunks)
        print()
        print(f"== {title} ==")
        print(f"chunks            : {stats.count}")
        print(f"chars  min/med/max: {stats.chars_min} / {stats.chars_median} / {stats.chars_max}")
        print(f"tokens med/max    : {stats.tokens_median} / {stats.tokens_max}")

        for index, chunk in enumerate(chunks[:show], start=1):
            source = chunk.metadata.get("source", "?")
            body = chunk.page_content.strip().replace("\n", " ")
            preview = body if len(body) <= 160 else body[:157] + "..."
            print()
            print(f"  [{index}] {source}  ({len(chunk.page_content)} chars)")
            print(f"      {preview}")
        if len(chunks) > show:
            print(f"\n  ... {len(chunks) - show} more chunks")

    def print_metrics(self, strategy: str, indexed: int, metrics: RetrievalMetrics, k: int) -> None:
        """Print the retrieval score block.

        Args:
            strategy: Strategy name shown in the heading.
            indexed: How many units were indexed. Callers pass chunks, or
                documents for the parent-document strategy.
            metrics: Scores to print.
            k: The retrieval depth the scores were measured at.
        """
        print()
        print(f"== retrieval scores: {strategy} ==")
        print(f"indexed           : {indexed}")
        print(f"queries scored    : {metrics.queries}")
        print(f"hit rate @ {k:<2}      : {metrics.hit_rate:.1%}")
        print(f"MRR @ {k:<2}         : {metrics.mrr:.3f}")