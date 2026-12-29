"""Check the public package surface and cross-module contracts."""

import chunking_core
from chunking_core.bootstrap import PER_QUERY_METRICS


def test_all_exported_names_are_importable():
    for name in chunking_core.__all__:
        assert hasattr(chunking_core, name), f"{name} missing from chunking_core"


def test_per_query_metric_keys_are_the_evaluator_keys():
    keys = {key for key, _, _ in PER_QUERY_METRICS}
    assert keys == {
        "hit",
        "rr",
        "ndcg",
        "context_precision",
        "passage_recall",
        "retrieved_tokens",
    }


def test_chunking_strategy_is_exported():
    from chunking_core import ChunkingStrategy

    assert chunking_core.ChunkingStrategy is ChunkingStrategy
