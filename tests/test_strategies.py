"""Contract tests for all eight strategy subclasses (offline)."""

import importlib

import pytest
from langchain_core.documents import Document

from chunking_core import BenchmarkDataset, ChunkingStrategy, Corpus, Settings

from benchmark.main import STRATEGIES

IDS = [display for _, _, display in STRATEGIES]
SAMPLE = "# Title\n\n## Section\n\nBilling text about refunds and invoices.\n"


def corpus_kinds():
    return set(BenchmarkDataset.open().metadata().kinds.values())


def load_strategy_class(module_name: str, class_name: str):
    return getattr(importlib.import_module(module_name), class_name)


@pytest.mark.parametrize("module_name,class_name,display", STRATEGIES, ids=IDS)
def test_strategy_metadata_and_defaults(module_name, class_name, display):
    cls = load_strategy_class(module_name, class_name)
    assert issubclass(cls, ChunkingStrategy)
    assert cls.name.startswith("strategy-")
    assert cls.title.strip()
    assert cls.description.strip()
    assert isinstance(cls.default_kinds, tuple)
    assert set(cls.default_kinds) <= corpus_kinds()
    if cls.default_chunk_size is not None:
        assert cls.default_chunk_size > 0
    if cls.default_overlap is not None:
        assert cls.default_overlap >= 0


@pytest.mark.parametrize("module_name,class_name,display", STRATEGIES, ids=IDS)
def test_build_parser_uses_strategy_name(module_name, class_name, display):
    cls = load_strategy_class(module_name, class_name)
    parser = cls(Settings()).build_parser()
    assert parser.parser.prog == cls.name


SPLITTING_STRATEGIES = [s for s in STRATEGIES if s[1] != "SemanticStrategy"]
SPLITTING_IDS = [display for _, _, display in SPLITTING_STRATEGIES]


@pytest.mark.parametrize(
    "module_name,class_name,display", SPLITTING_STRATEGIES, ids=SPLITTING_IDS
)
def test_split_produces_chunks_offline(module_name, class_name, display):
    cls = load_strategy_class(module_name, class_name)
    kind = cls.default_kinds[0] if cls.default_kinds else "markdown"
    strategy = cls(Settings(kinds=[kind]))

    chunk = Document(page_content=SAMPLE, metadata={"source": "sample", "kind": kind})
    chunks = strategy.split([chunk])

    assert chunks, f"{display} produced no chunks"
    assert all(isinstance(item, Document) for item in chunks)
    assert all(item.page_content for item in chunks)


def test_semantic_strategy_exposes_threshold_options():
    cls = load_strategy_class("strategy_06_semantic.strategy", "SemanticStrategy")
    parsed = cls(Settings()).build_parser().parse(["--threshold", "90"])
    assert parsed.extras["threshold"] == 90.0
    assert parsed.extras["threshold_type"] == "percentile"


def test_semantic_strategy_has_no_size_options():
    cls = load_strategy_class("strategy_06_semantic.strategy", "SemanticStrategy")
    parser = cls(Settings()).build_parser().parser
    option_strings = {opt for action in parser._actions for opt in action.option_strings}
    assert "--chunk-size" not in option_strings
    assert "--overlap" not in option_strings


def test_parent_document_exposes_parent_chunk_size():
    cls = load_strategy_class(
        "strategy_07_parent_document.strategy", "ParentDocumentStrategy"
    )
    parsed = cls(Settings()).build_parser().parse(["--parent-chunk-size", "3000"])
    assert parsed.extras["parent_chunk_size"] == 3000
