"""Chunk statistics and console reporting.

``ChunkReporter`` turns chunks into the size profile printed by every example,
and retrieval metrics into the score block. Token counts use the embedding
model's own tokenizer (see ``tokenize.py``), so the numbers are not inflated by
a mismatched tokenizer.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from langchain_core.documents import Document

from .evaluate import RetrievalMetrics
from .tokenize import TokenCounter


@dataclass(frozen=True)
class ChunkStats:
    """Size profile of a set of chunks.

    Attributes:
        count: Number of chunks.
        chars_min: Smallest chunk, in characters.
        chars_median: Median chunk size, in characters.
        chars_max: Largest chunk, in characters.
        tokens_median: Median chunk size, in tokens.
        tokens_avg: Average chunk size, in tokens.
        tokens_p95: 95th percentile chunk size, in tokens.
        tokens_max: Largest chunk, in tokens.
    """

    count: int
    chars_min: int
    chars_median: int
    chars_max: int
    tokens_median: int
    tokens_avg: int
    tokens_p95: int
    tokens_max: int


def _percentile(values: list[int], fraction: float) -> int:
    """Return the value at the given percentile (0.0-1.0) of a sorted list."""
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


class ChunkReporter:
    """Prints chunk statistics and retrieval metrics to the console."""

    def __init__(self) -> None:
        """Initialise the reporter with a lazy token counter."""
        self._counter = TokenCounter()

    @property
    def tokenizer_name(self) -> str:
        """Name of the tokenizer used for the token columns."""
        return self._counter.name

    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the embedding model's tokenizer.

        Args:
            text: Text to measure.

        Returns:
            The token count under the active tokenizer.
        """
        return self._counter.count(text)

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
            tokens_avg=int(statistics.mean(tokens)) if tokens else 0,
            tokens_p95=_percentile(tokens, 0.95),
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
        print(f"chunks             : {stats.count}")
        print(f"chars  min/med/max : {stats.chars_min} / {stats.chars_median} / {stats.chars_max}")
        print(
            f"tokens med/avg/p95/max ({self.tokenizer_name}): "
            f"{stats.tokens_median} / {stats.tokens_avg} / {stats.tokens_p95} / {stats.tokens_max}"
        )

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
        print(f"hit rate @ {k:<2}    : {metrics.hit_rate:.1%}")
        print(f"recall @ {k:<2}      : {metrics.recall:.1%}")
        print(f"precision @ {k:<2}   : {metrics.precision:.1%}")
        print(f"MRR @ {k:<2}         : {metrics.mrr:.3f}")
        print(f"NDCG @ {k:<2}        : {metrics.ndcg:.3f}")
        print(f"MAP @ {k:<2}         : {metrics.map:.3f}")
        print(f"mean rank @ {k:<2}   : {metrics.mean_rank:.2f}")
        print(f"retrieved tokens  : {metrics.retrieved_tokens:.0f} avg / query")
        print(f"context relevance : {metrics.context_relevance:.1%}")
        print(f"context redundancy: {metrics.context_redundancy:.1%}")
        print(f"context diversity : {metrics.context_diversity:.1%}")
        print(f"token efficiency  : {metrics.token_efficiency:.1%}")
        print(f"duplicate context : {metrics.duplicate_context_ratio:.1%}")
        print(f"context coverage  : {metrics.context_completeness:.1%}")
