"""Unit tests for the benchmark package's configuration."""

import importlib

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
