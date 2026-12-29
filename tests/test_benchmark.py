"""Unit tests for the benchmark package's configuration."""

import importlib

import pytest

from chunking_core import ChunkingStrategy
from chunking_core.bootstrap import PER_QUERY_METRICS

from benchmark.main import (
    DEFAULT_KINDS,
    PAIRWISE_KEYS,
    STRATEGIES,
    BenchmarkCli,
    BenchmarkRunner,
)


def test_eight_strategies_are_registered():
    assert len(STRATEGIES) == 8


def test_strategy_display_names_are_unique():
    displays = [display for _, _, display in STRATEGIES]
    assert len(displays) == len(set(displays))


def test_every_registered_module_exposes_a_chunking_strategy():
    for module_name, class_name, _ in STRATEGIES:
        cls = getattr(importlib.import_module(module_name), class_name)
        assert issubclass(cls, ChunkingStrategy)


def test_common_corpus_is_markdown_and_html():
    assert DEFAULT_KINDS == ["markdown", "html"]


def test_pairwise_keys_are_valid_per_query_metrics():
    metric_keys = {key for key, _, _ in PER_QUERY_METRICS}
    assert set(PAIRWISE_KEYS) <= metric_keys


def test_runner_stores_configuration():
    runner = BenchmarkRunner(
        kinds=["markdown"], split="test", ks=[1, 5], seed=7, resamples=100
    )
    assert runner.kinds == ["markdown"]
    assert runner.split == "test"
    assert runner.ks == [1, 5]
    assert runner.k == 1  # primary k is the first of ks
    assert runner.seed == 7
    assert runner.resamples == 100
    assert runner.save is True
    assert runner.runs_dir == "data/runs"


def test_cli_defaults():
    args = BenchmarkCli()._parser.parse_args([])
    assert args.kinds == DEFAULT_KINDS
    assert args.split == "test"
    assert args.ks == [5]
    assert args.resamples == 2000
    assert args.seed == 42
    assert args.runs_dir == "data/runs"
    assert args.no_save is False


def test_cli_accepts_overrides():
    args = BenchmarkCli()._parser.parse_args(
        [
            "--kinds",
            "markdown",
            "html",
            "prose",
            "--split",
            "all",
            "--ks",
            "1",
            "3",
            "5",
            "10",
            "20",
            "--seed",
            "1",
            "--no-save",
            "--runs-dir",
            "/tmp/runs",
        ]
    )
    assert args.kinds == ["markdown", "html", "prose"]
    assert args.split == "all"
    assert args.ks == [1, 3, 5, 10, 20]
    assert args.seed == 1
    assert args.no_save is True
    assert args.runs_dir == "/tmp/runs"


def test_repeats_default_and_clamp():
    assert BenchmarkRunner(kinds=["markdown"], split="test", ks=[5], seed=1, resamples=10).repeats == 1
    assert BenchmarkRunner(kinds=["markdown"], split="test", ks=[5], repeats=0, seed=1, resamples=10).repeats == 1
    assert BenchmarkRunner(kinds=["markdown"], split="test", ks=[5], repeats=3, seed=1, resamples=10).repeats == 3


def test_cli_accepts_repeats():
    args = BenchmarkCli()._parser.parse_args(["--repeats", "3"])
    assert args.repeats == 3
    assert BenchmarkCli()._parser.parse_args([]).repeats == 1


def test_run_variance_stat_mean_and_std():
    from benchmark.main import RunVariance

    stat = RunVariance.stat([1.0, 3.0])
    assert stat.mean == 2.0
    assert stat.std == 1.0
    single = RunVariance.stat([0.5])
    assert single.mean == 0.5 and single.std == 0.0
    empty = RunVariance.stat([])
    assert empty.mean == 0.0 and empty.std == 0.0


def test_run_variance_summarize_across_repeats():
    from types import SimpleNamespace
    from benchmark.main import RunVariance

    def row(hit, mrr, ndcg=0.9, tokens=100.0):
        return [("01 Fixed character", {5: SimpleNamespace(
            hit_rate=hit, mrr=mrr, ndcg=ndcg, retrieved_tokens=tokens)}, "")]

    per_repeat = [row(0.9, 0.8), row(1.0, 0.9)]
    summary = RunVariance.summarize(per_repeat, 5)
    assert summary["01 Fixed character"]["hit_rate"].mean == pytest.approx(0.95)
    assert summary["01 Fixed character"]["hit_rate"].std == pytest.approx(0.05)
    assert summary["01 Fixed character"]["mrr"].mean == pytest.approx(0.85)


def test_print_variance_renders_table(capsys):
    from types import SimpleNamespace

    def row(hit):
        return [("01 Fixed character", {5: SimpleNamespace(
            hit_rate=hit, mrr=0.8, ndcg=0.9, retrieved_tokens=100.0)}, "")]

    runner = BenchmarkRunner(kinds=["markdown"], split="test", ks=[5], repeats=2, seed=1, resamples=10)
    runner._print_variance([row(0.9), row(1.0)])
    out = capsys.readouterr().out
    assert "Run-to-run variance over 2 repeats" in out
    assert "01 Fixed character" in out
    assert "0.950" in out


def test_checkpoint_resume_rebuilds_metrics(tmp_path):
    from chunking_core import RunCheckpoint, Settings
    from chunking_core.evaluate import RetrievalMetrics
    from benchmark.main import OperationalProfiler

    metrics = RetrievalMetrics(
        hit_rate=1.0, recall=1.0, precision=0.2, mrr=0.9, ndcg=1.0, map=1.0,
        mean_rank=1.0, retrieved_tokens=100.0,
        context_relevance=0.5, context_redundancy=0.1, context_diversity=0.9,
        token_efficiency=0.8, duplicate_context_ratio=0.0, context_completeness=0.9,
        queries=2, details=[{"question": "q"}],
    )
    from chunking_core import StrategyResult

    result = StrategyResult(
        strategy="01 Fixed character",
        note="a note",
        metrics={5: metrics.to_dict()},
        details={5: metrics.details},
        operational={"chunks": 3, "index_seconds": 1.0, "query_latency_p95_ms": 5.0,
                     "tokens_total": 10, "tokens_avg": 3.3, "tokens_median": 3.0,
                     "tokens_p95": 4.0, "tokens_max": 4, "index_chunks_per_s": 3.0,
                     "index_tokens_per_s": 10.0, "query_latency_mean_ms": 2.0,
                     "query_latency_p50_ms": 2.0, "queries_timed": 2, "peak_rss_mb": 10.0,
                     "storage_points": 3, "storage_vector_bytes": 300, "chunk_seconds": 0.2,
                     "embed_seconds": 0.8},
        params={"chunk_size": 1000, "overlap": 150},
    )
    checkpoint_path = tmp_path / "ck.json"
    RunCheckpoint(checkpoint_path).record("01 Fixed character", result.to_dict())

    runner = BenchmarkRunner(
        kinds=["markdown"], split="test", ks=[5], seed=1, resamples=10,
        checkpoint_path=str(checkpoint_path),
    )
    resumed = runner._resume("01 Fixed character", OperationalProfiler())
    assert resumed is not None
    restored, metrics_by_k, operational = resumed
    assert restored.strategy == "01 Fixed character"
    assert restored.note == "a note"
    assert metrics_by_k[5].hit_rate == 1.0
    assert metrics_by_k[5].details == [{"question": "q"}]
    assert operational.chunks == 3
    assert runner._resume("02 Recursive (default)", OperationalProfiler()) is None


def test_cli_accepts_checkpoint():
    args = BenchmarkCli()._parser.parse_args(["--checkpoint", "/tmp/ck.json"])
    assert args.checkpoint == "/tmp/ck.json"
    assert BenchmarkCli()._parser.parse_args([]).checkpoint is None
