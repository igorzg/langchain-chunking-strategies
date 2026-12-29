"""Unit tests for chunk statistics, token reporting and metric printing."""

import pytest
from langchain_core.documents import Document

from chunking_core import ChunkReporter, ChunkStats, RetrievalMetrics
from chunking_core.report import _percentile


class FakeCounter:
    """Deterministic word-counting token counter."""

    name = "words (test)"

    @staticmethod
    def count(text: str) -> int:
        return len(text.split())


def make_reporter() -> ChunkReporter:
    reporter = ChunkReporter()
    reporter._counter = FakeCounter()
    return reporter


def test_percentile_edge_cases():
    assert _percentile([], 0.5) == 0
    assert _percentile([5], 0.95) == 5
    assert _percentile([1, 2, 3, 4, 5], 0.0) == 1
    assert _percentile([1, 2, 3, 4, 5], 1.0) == 5
    assert _percentile([1, 2, 3, 4, 5], 0.95) == 5


def test_stats_on_known_chunks():
    reporter = make_reporter()
    chunks = [
        Document(page_content="a b"),
        Document(page_content="a b c"),
        Document(page_content="a b c d e"),
    ]
    stats = reporter.stats(chunks)
    assert stats.count == 3
    assert stats.chars_min == 3
    assert stats.chars_median == 5
    assert stats.chars_max == 9
    assert stats.tokens_median == 3
    assert stats.tokens_avg == 3
    assert stats.tokens_p95 == 5
    assert stats.tokens_max == 5


def test_stats_on_empty_list_is_zeroed():
    reporter = make_reporter()
    stats = reporter.stats([])
    assert stats.count == 0
    assert stats.chars_min == 0
    assert stats.chars_median == 0
    assert stats.chars_max == 0
    assert stats.tokens_median == 0
    assert stats.tokens_avg == 0
    assert stats.tokens_p95 == 0
    assert stats.tokens_max == 0


def test_count_tokens_delegates_to_active_counter():
    reporter = make_reporter()
    assert reporter.count_tokens("one two three four") == 4
    assert reporter.tokenizer_name == "words (test)"


def test_print_chunks_reports_stats_and_truncation(capsys):
    reporter = make_reporter()
    chunks = [Document(page_content=f"chunk number {i}") for i in range(5)]
    reporter.print_chunks("Demo", chunks, show=2)
    out = capsys.readouterr().out
    assert "== Demo ==" in out
    assert "chunks             : 5" in out
    assert "more chunks" in out
    assert "Demo" in out


def test_print_chunks_without_truncation(capsys):
    reporter = make_reporter()
    chunks = [Document(page_content="only chunk")]
    reporter.print_chunks("Demo", chunks, show=3)
    out = capsys.readouterr().out
    assert "more chunks" not in out


def test_print_metrics_formats_each_metric(capsys):
    reporter = make_reporter()
    metrics = RetrievalMetrics(
        hit_rate=0.5,
        recall=0.6,
        precision=0.2,
        mrr=0.75,
        ndcg=0.8,
        map=0.7,
        mean_rank=2.0,
        retrieved_tokens=100.0,
        queries=2,
    )
    reporter.print_metrics("demo-strategy", indexed=7, metrics=metrics, k=3)
    out = capsys.readouterr().out
    assert "retrieval scores: demo-strategy" in out
    assert "indexed           : 7" in out
    assert "queries scored    : 2" in out
    assert "hit rate @ 3" in out and "50.0%" in out
    assert "recall @ 3" in out and "60.0%" in out
    assert "precision @ 3" in out and "20.0%" in out
    assert "MRR @ 3" in out and "0.750" in out
    assert "NDCG @ 3" in out and "0.800" in out
    assert "MAP @ 3" in out and "0.700" in out
    assert "mean rank @ 3" in out and "2.00" in out
    assert "retrieved tokens  : 100 avg / query" in out


def test_chunk_stats_is_frozen():
    stats = ChunkStats(
        count=1,
        chars_min=1,
        chars_median=1,
        chars_max=1,
        tokens_median=1,
        tokens_avg=1,
        tokens_p95=1,
        tokens_max=1,
    )
    with pytest.raises(Exception):
        stats.count = 2  # type: ignore[misc]
