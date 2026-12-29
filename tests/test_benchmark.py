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
        kinds=["markdown"], split="test", k=5, seed=7, resamples=100
    )
    assert runner.kinds == ["markdown"]
    assert runner.split == "test"
    assert runner.k == 5
    assert runner.seed == 7
    assert runner.resamples == 100


def test_cli_defaults():
    args = BenchmarkCli()._parser.parse_args([])
    assert args.kinds == DEFAULT_KINDS
    assert args.split == "test"
    assert args.k == 5
    assert args.resamples == 2000
    assert args.seed == 42


def test_cli_accepts_overrides():
    args = BenchmarkCli()._parser.parse_args(
        ["--kinds", "markdown", "html", "prose", "--split", "all", "--k", "3", "--seed", "1"]
    )
    assert args.kinds == ["markdown", "html", "prose"]
    assert args.split == "all"
    assert args.k == 3
    assert args.seed == 1
