"""Offline tests for the lexical reranker and the ablation CLI surface."""

import pytest
from langchain_core.documents import Document

from chunking_core import LexicalReranker, Reranker, RerankingRetriever
from benchmark.ablation import AblationCli, AblationRunner


def docs():
    return [
        Document(page_content="Refunds are issued within five business days."),
        Document(page_content="Invoices are due fourteen days after issuance."),
        Document(page_content="Webhook deliveries are retried up to eight times."),
    ]


def test_reranker_interface_is_abstract():
    with pytest.raises(TypeError):
        Reranker()  # type: ignore[abstract]


def test_rerank_puts_best_overlap_first():
    reranked = LexicalReranker().rerank("When are invoices due?", docs(), top_n=3)
    assert reranked[0].page_content.startswith("Invoices are due")


def test_rerank_respects_top_n():
    assert len(LexicalReranker().rerank("refunds", docs(), top_n=1)) == 1


def test_rerank_stable_on_ties():
    items = [Document(page_content="alpha one"), Document(page_content="alpha two")]
    reranked = LexicalReranker().rerank("alpha", items, top_n=2)
    assert [d.page_content for d in reranked] == ["alpha one", "alpha two"]


def test_rerank_handles_empty_query_tokens():
    items = docs()
    assert LexicalReranker().rerank("the of", items, top_n=2) == items[:2]


class StubRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = 0

    def invoke(self, question):
        self.calls += 1
        return list(self.results)


def test_reranking_retriever_retrieves_then_reranks():
    stub = StubRetriever(docs())
    retriever = RerankingRetriever(stub, LexicalReranker(), top_n=1, retrieve_k=3)
    result = retriever.invoke("When are invoices due?")
    assert stub.calls == 1
    assert len(result) == 1
    assert result[0].page_content.startswith("Invoices are due")


def test_reranking_retriever_truncates_candidates_to_retrieve_k():
    seen = {}

    class SpyReranker(Reranker):
        def rerank(self, query, documents, top_n):
            seen["count"] = len(documents)
            return documents[:top_n]

    stub = StubRetriever(docs())
    retriever = RerankingRetriever(stub, SpyReranker(), top_n=1, retrieve_k=2)
    retriever.invoke("refunds")
    assert seen["count"] == 2


def test_ablation_cli_defaults():
    args = AblationCli()._parser.parse_args([])
    assert args.which == "all"
    assert args.kinds is None
    assert args.split == "test"
    assert args.k == 5


def test_ablation_cli_accepts_overrides():
    args = AblationCli()._parser.parse_args(
        ["--which", "late", "--kinds", "markdown", "--split", "all", "--k", "3"]
    )
    assert args.which == "late"
    assert args.kinds == ["markdown"]
    assert args.split == "all"
    assert args.k == 3


def test_ablation_runner_stores_configuration():
    runner = AblationRunner(kinds=["markdown"], split="test", k=3)
    assert runner.kinds == ["markdown"]
    assert runner.split == "test"
    assert runner.k == 3


def test_ablation_cli_accepts_embedding_choice_and_models():
    args = AblationCli()._parser.parse_args(["--which", "embedding", "--models", "nomic-embed-text", "all-minilm"])
    assert args.which == "embedding"
    assert args.models == ["nomic-embed-text", "all-minilm"]


def test_ablation_cli_has_new_choices():
    for choice in ("semantic-threshold", "separators", "parent-size"):
        args = AblationCli()._parser.parse_args(["--which", choice])
        assert args.which == choice


def test_runner_exposes_new_ablation_methods():
    runner = AblationRunner(kinds=["markdown"], split="test", k=3)
    assert callable(runner.semantic_threshold)
    assert callable(runner.separators)
    assert callable(runner.parent_size)


def test_separator_variants_are_distinct():
    from benchmark.ablation import DEFAULT_SEPARATOR_VARIANTS

    floors = [tuple(seps) for _, seps in DEFAULT_SEPARATOR_VARIANTS]
    assert len(set(floors)) == len(floors)


def test_separators_option_overrides_class_default():
    from chunking_core import Settings
    from strategy_02_recursive.strategy import RecursiveStrategy

    default = RecursiveStrategy(Settings(kinds=["markdown"]))
    assert default.separators == default.SEPARATORS

    overridden = RecursiveStrategy(
        Settings(kinds=["markdown"], extras={"separators": ["\n\n", "\n"]})
    )
    assert overridden.separators == ["\n\n", "\n"]


def test_separators_cli_option_lands_in_extras():
    from chunking_core import Settings
    from strategy_04_token_based.strategy import TokenBasedStrategy

    strategy = TokenBasedStrategy(Settings())
    parsed = strategy.build_parser().parse(["--separators", "\n\n", "\n"])
    assert parsed.extras["separators"] == ["\n\n", "\n"]


def test_semantic_vs_recursive_is_a_valid_choice():
    args = AblationCli()._parser.parse_args(["--which", "semantic-vs-recursive"])
    assert args.which == "semantic-vs-recursive"


def test_runner_exposes_semantic_vs_recursive():
    runner = AblationRunner(kinds=["markdown"], split="test", k=3)
    assert callable(runner.semantic_vs_recursive)


def test_hybrid_is_a_valid_choice():
    args = AblationCli()._parser.parse_args(["--which", "hybrid"])
    assert args.which == "hybrid"


def test_runner_exposes_hybrid():
    runner = AblationRunner(kinds=["markdown"], split="test", k=3)
    assert callable(runner.hybrid)
