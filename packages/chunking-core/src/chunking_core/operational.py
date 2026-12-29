"""Operational metrics: the cost side of a benchmark run.

Retrieval quality alone does not rank chunking strategies — the mandate asks for
operational cost too: how many chunks a strategy produces, how large they are in
tokens, how long indexing takes, how fast queries are and how much memory and
storage the run consumed.

Pieces:

- :class:`Stopwatch` — a context manager measuring wall time.
- :class:`TimedRetriever` — wraps a retriever and records the latency of every
  ``invoke`` call.
- :class:`OperationalProfiler` — reduces the measurements to an
  :class:`OperationalMetrics` record.
- :class:`OperationalMetrics` — the record, with ``to_dict`` / ``from_dict`` for
  persistence inside an :class:`ExperimentRun`.

All timings are wall-clock seconds measured with ``time.perf_counter``. Memory
is the process peak RSS, a high-water mark — it does not fall between
strategies, so compare it as a ceiling rather than a per-strategy delta. Storage
is the Qdrant point count plus an estimate of vector bytes (points x dimension x
4), not a disk measurement.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from .tokenize import TokenCounter


class Stopwatch:
    """Context manager measuring elapsed wall time in seconds.

    Example::

        with Stopwatch() as watch:
            do_work()
        print(watch.elapsed)
    """

    def __init__(self) -> None:
        self._start: float | None = None
        self.elapsed: float = 0.0

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._start is not None:
            self.elapsed = time.perf_counter() - self._start


class TimedRetriever:
    """Wraps a retriever and records the latency of every ``invoke``.

    Args:
        retriever: Any object with an ``invoke(question)`` method (a LangChain
            retriever, or a stand-in such as the late-chunking retriever).
    """

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever
        self.latencies: list[float] = []

    def invoke(self, question: str) -> Any:
        """Call the wrapped retriever, recording the elapsed seconds.

        The latency is recorded even when the call raises.
        """
        start = time.perf_counter()
        try:
            return self.retriever.invoke(question)
        finally:
            self.latencies.append(time.perf_counter() - start)

    @property
    def count(self) -> int:
        """How many calls have been timed."""
        return len(self.latencies)


@dataclass(frozen=True)
class OperationalMetrics:
    """Operational profile of one strategy run.

    Attributes:
        chunks: How many chunks (or returned units) the strategy produced.
        tokens_total: Sum of chunk token counts.
        tokens_avg: Average chunk size in tokens.
        tokens_median: Median chunk size in tokens.
        tokens_p95: 95th percentile chunk size in tokens.
        tokens_max: Largest chunk in tokens.
        index_seconds: Wall time for the indexing step (chunk + embed + index).
        chunk_seconds: Wall time of the chunking step, when measured separately
            (0 when the strategy builds chunks inside its own retriever path).
        embed_seconds: ``index_seconds - chunk_seconds``: embedding + vector
            insertion, when chunking was timed separately.
        index_chunks_per_s: Chunks indexed per second of ``index_seconds``.
        index_tokens_per_s: Tokens indexed per second of ``index_seconds``.
        query_latency_mean_ms: Mean retrieval latency per query.
        query_latency_p50_ms: Median retrieval latency.
        query_latency_p95_ms: 95th percentile retrieval latency.
        queries_timed: How many queries were timed.
        peak_rss_mb: Process peak resident set size in MiB (a ceiling, not a delta).
        storage_points: Points stored in the vector store (0 for in-memory runs).
        storage_vector_bytes: Estimated vector storage in bytes.
    """

    chunks: int
    tokens_total: int
    tokens_avg: float
    tokens_median: float
    tokens_p95: float
    tokens_max: int
    index_seconds: float
    index_chunks_per_s: float
    index_tokens_per_s: float
    query_latency_mean_ms: float
    query_latency_p50_ms: float
    query_latency_p95_ms: float
    queries_timed: int
    peak_rss_mb: float
    storage_points: int
    storage_vector_bytes: int
    chunk_seconds: float = 0.0
    embed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return the metrics as a JSON-serialisable dict."""
        return {
            "chunks": self.chunks,
            "tokens_total": self.tokens_total,
            "tokens_avg": self.tokens_avg,
            "tokens_median": self.tokens_median,
            "tokens_p95": self.tokens_p95,
            "tokens_max": self.tokens_max,
            "index_seconds": self.index_seconds,
            "index_chunks_per_s": self.index_chunks_per_s,
            "index_tokens_per_s": self.index_tokens_per_s,
            "query_latency_mean_ms": self.query_latency_mean_ms,
            "query_latency_p50_ms": self.query_latency_p50_ms,
            "query_latency_p95_ms": self.query_latency_p95_ms,
            "queries_timed": self.queries_timed,
            "peak_rss_mb": self.peak_rss_mb,
            "storage_points": self.storage_points,
            "storage_vector_bytes": self.storage_vector_bytes,
            "chunk_seconds": self.chunk_seconds,
            "embed_seconds": self.embed_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OperationalMetrics":
        """Rebuild metrics from :meth:`to_dict` output.

        Older records without the timing split fields default them to 0.0.
        """
        defaults = {"chunk_seconds": 0.0, "embed_seconds": 0.0}
        return cls(
            **{
                name: data.get(name, defaults.get(name, 0))
                for name in cls.__dataclass_fields__
            }
        )


class OperationalProfiler:
    """Reduces raw timings to an :class:`OperationalMetrics` record.

    Args:
        token_counter: Counter for chunk token sizes. Defaults to the embedding
            model's tokenizer; inject a deterministic one in tests.
    """

    def __init__(self, token_counter: TokenCounter | None = None) -> None:
        self._counter = token_counter or TokenCounter()

    @staticmethod
    def _percentile(values: list[float], fraction: float) -> float:
        """Linear-interpolated percentile of an unsorted list."""
        if not values:
            return 0.0
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        low = int(position)
        high = min(len(ordered) - 1, low + 1)
        weight = position - low
        return ordered[low] * (1.0 - weight) + ordered[high] * weight

    @staticmethod
    def peak_rss_mb() -> float:
        """Return process peak resident set size in MiB.

        ``resource.ru_maxrss`` is in bytes on macOS and in kilobytes on Linux,
        so the value is normalised by platform.
        """
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return value / (1024 * 1024)
        return value / 1024

    def build(
        self,
        *,
        chunks: list[Document],
        index_seconds: float,
        latencies: list[float],
        storage_points: int = 0,
        storage_vector_bytes: int = 0,
        chunk_seconds: float = 0.0,
    ) -> OperationalMetrics:
        """Assemble the operational record.

        Args:
            chunks: The chunks the strategy produced (for token size stats).
            index_seconds: Wall time of the indexing step.
            latencies: Per-query retrieval latencies, in seconds.
            storage_points: Points stored in the vector store.
            storage_vector_bytes: Estimated vector storage in bytes.

        Returns:
            The complete :class:`OperationalMetrics`.
        """
        tokens = [self._counter.count(chunk.page_content) for chunk in chunks]
        total = sum(tokens)
        seconds = max(index_seconds, 0.0)

        latencies_ms = [value * 1000.0 for value in latencies]

        return OperationalMetrics(
            chunks=len(chunks),
            tokens_total=total,
            tokens_avg=(total / len(tokens)) if tokens else 0.0,
            tokens_median=self._percentile(tokens, 0.5),
            tokens_p95=self._percentile(tokens, 0.95),
            tokens_max=max(tokens) if tokens else 0,
            index_seconds=seconds,
            index_chunks_per_s=(len(chunks) / seconds) if seconds > 0 else 0.0,
            index_tokens_per_s=(total / seconds) if seconds > 0 else 0.0,
            query_latency_mean_ms=(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0,
            query_latency_p50_ms=self._percentile(latencies_ms, 0.5),
            query_latency_p95_ms=self._percentile(latencies_ms, 0.95),
            queries_timed=len(latencies_ms),
            peak_rss_mb=self.peak_rss_mb(),
            storage_points=storage_points,
            storage_vector_bytes=storage_vector_bytes,
            chunk_seconds=max(chunk_seconds, 0.0),
            embed_seconds=max(seconds - max(chunk_seconds, 0.0), 0.0),
        )
