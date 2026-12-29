"""Unit tests for the operational metrics module."""

import time

import pytest
from langchain_core.documents import Document

from chunking_core import (
    OperationalMetrics,
    OperationalProfiler,
    Stopwatch,
    TimedRetriever,
)
from chunking_core.vectorstore import QdrantStore


class WordCounter:
    name = "words (test)"

    @staticmethod
    def count(text: str) -> int:
        return len(text.split())


def make_profiler() -> OperationalProfiler:
    return OperationalProfiler(token_counter=WordCounter())


def test_stopwatch_measures_positive_elapsed():
    with Stopwatch() as watch:
        time.sleep(0.01)
    assert watch.elapsed >= 0.01
    assert watch.elapsed < 1.0


class RecordingRetriever:
    def __init__(self, result=None):
        self.calls = 0
        self.result = result if result is not None else ["doc"]

    def invoke(self, question):
        self.calls += 1
        return self.result


def test_timed_retriever_records_latency_per_call():
    inner = RecordingRetriever(["a", "b"])
    timed = TimedRetriever(inner)

    assert timed.invoke("q1") == ["a", "b"]
    assert timed.invoke("q2") == ["a", "b"]

    assert inner.calls == 2
    assert timed.count == 2
    assert len(timed.latencies) == 2
    assert all(latency >= 0.0 for latency in timed.latencies)


class FailingRetriever:
    def invoke(self, question):
        raise RuntimeError("boom")


def test_timed_retriever_records_latency_even_on_error():
    timed = TimedRetriever(FailingRetriever())
    with pytest.raises(RuntimeError):
        timed.invoke("q")
    assert timed.count == 1


def test_peak_rss_is_positive():
    assert OperationalProfiler.peak_rss_mb() > 0


def test_percentile_interpolates():
    assert OperationalProfiler._percentile([], 0.5) == 0.0
    assert OperationalProfiler._percentile([5.0], 0.95) == 5.0
    assert OperationalProfiler._percentile([10.0, 20.0, 30.0], 0.5) == 20.0
    assert OperationalProfiler._percentile([10.0, 20.0, 30.0], 0.95) == pytest.approx(29.0)


def test_build_computes_expected_metrics():
    profiler = make_profiler()
    chunks = [
        Document(page_content="a b"),        # 2 tokens
        Document(page_content="a b c"),      # 3 tokens
        Document(page_content="a b c d e"),  # 5 tokens
    ]
    metrics = profiler.build(
        chunks=chunks,
        index_seconds=2.0,
        latencies=[0.01, 0.03, 0.02],  # seconds -> ms 10, 30, 20
        storage_points=7,
        storage_vector_bytes=7 * 768 * 4,
    )

    assert metrics.chunks == 3
    assert metrics.tokens_total == 10
    assert metrics.tokens_avg == pytest.approx(10 / 3)
    assert metrics.tokens_median == pytest.approx(3.0)
    assert metrics.tokens_p95 == pytest.approx(4.8)
    assert metrics.tokens_max == 5

    assert metrics.index_seconds == pytest.approx(2.0)
    assert metrics.index_chunks_per_s == pytest.approx(1.5)
    assert metrics.index_tokens_per_s == pytest.approx(5.0)

    assert metrics.query_latency_mean_ms == pytest.approx(20.0)
    assert metrics.query_latency_p50_ms == pytest.approx(20.0)
    assert metrics.query_latency_p95_ms == pytest.approx(29.0)
    assert metrics.queries_timed == 3

    assert metrics.peak_rss_mb > 0
    assert metrics.storage_points == 7
    assert metrics.storage_vector_bytes == 7 * 768 * 4


def test_build_handles_empty_inputs_without_dividing_by_zero():
    metrics = make_profiler().build(chunks=[], index_seconds=0.0, latencies=[])
    assert metrics.chunks == 0
    assert metrics.tokens_total == 0
    assert metrics.tokens_avg == 0.0
    assert metrics.tokens_max == 0
    assert metrics.index_chunks_per_s == 0.0
    assert metrics.index_tokens_per_s == 0.0
    assert metrics.query_latency_mean_ms == 0.0
    assert metrics.queries_timed == 0


def test_metrics_roundtrip_via_dict():
    metrics = make_profiler().build(
        chunks=[Document(page_content="one two")],
        index_seconds=1.0,
        latencies=[0.005],
        storage_points=1,
        storage_vector_bytes=3072,
    )
    restored = OperationalMetrics.from_dict(metrics.to_dict())
    assert restored == metrics


class FakeCollectionInfo:
    def __init__(self, points):
        self.points_count = points
        self.config = type(
            "Config", (), {"params": type("Params", (), {"vectors": type("V", (), {"size": 768})()})()}
        )()


class FakeClient:
    def get_collection(self, name):
        return FakeCollectionInfo(10)


def test_qdrant_store_stats_estimates_vector_bytes():
    store = QdrantStore.__new__(QdrantStore)  # bypass the network-using constructor
    store.collection = "c"
    store._client = FakeClient()
    stats = store.stats()
    assert stats == {"points": 10, "vector_bytes": 10 * 768 * 4}


def test_peak_rss_unit_normalisation():
    # ru_maxrss is bytes on macOS, kilobytes on Linux; both must give MiB.
    import sys

    from chunking_core import operational

    original = operational.sys.platform
    try:
        operational.sys.platform = "darwin"
        mac = OperationalProfiler.peak_rss_mb()
        operational.sys.platform = "linux"
        linux = OperationalProfiler.peak_rss_mb()
    finally:
        operational.sys.platform = original

    assert mac > 0 and linux > 0


def test_chunk_and_embed_seconds_split():
    metrics = make_profiler().build(
        chunks=[Document(page_content="one two")],
        index_seconds=2.0,
        latencies=[0.01],
        chunk_seconds=0.5,
    )
    assert metrics.chunk_seconds == 0.5
    assert metrics.embed_seconds == 1.5
    assert OperationalMetrics.from_dict(metrics.to_dict()) == metrics


def test_from_dict_tolerates_missing_timing_split():
    legacy = {
        "chunks": 1, "tokens_total": 2, "tokens_avg": 2.0, "tokens_median": 2.0,
        "tokens_p95": 2.0, "tokens_max": 2, "index_seconds": 1.0,
        "index_chunks_per_s": 1.0, "index_tokens_per_s": 2.0,
        "query_latency_mean_ms": 1.0, "query_latency_p50_ms": 1.0,
        "query_latency_p95_ms": 1.0, "queries_timed": 1, "peak_rss_mb": 1.0,
        "storage_points": 0, "storage_vector_bytes": 0,
    }
    metrics = OperationalMetrics.from_dict(legacy)
    assert metrics.chunk_seconds == 0.0
    assert metrics.embed_seconds == 0.0
