"""Unit tests for the evaluation metrics with hand-computed expected values.

These do not touch Ollama, Qdrant or the network: the retriever is a stub and
the token counter is deterministic, so the numbers are exact.
"""

import pytest
from langchain_core.documents import Document

from chunking_core import EvaluationCase, Evaluator


class WordCounter:
    """Deterministic token counter for tests: one token per whitespace word."""

    name = "words (test)"

    @staticmethod
    def count(text: str) -> int:
        return len(text.split())


class FakeRetriever:
    """Returns a fixed list of documents per question."""

    def __init__(self, mapping: dict[str, list[Document]]) -> None:
        self._mapping = mapping

    def invoke(self, question: str) -> list[Document]:
        return self._mapping[question]


def make_evaluator() -> Evaluator:
    return Evaluator(token_counter=WordCounter())


def test_single_hit_and_miss_exact_values():
    cases = [
        EvaluationCase(question="q1", passages=("alpha",), kind="x"),
        EvaluationCase(question="q2", passages=("beta",), kind="x"),
    ]
    retriever = FakeRetriever(
        {
            "q1": [Document(page_content="alpha is here")],  # hit at rank 1, 3 words
            "q2": [Document(page_content="nothing relevant")],  # miss, 2 words
        }
    )
    metrics = make_evaluator().score(retriever, cases, k=5)

    assert metrics.queries == 2
    assert metrics.hit_rate == 0.5
    assert metrics.mrr == 0.5  # (1/1 + 0) / 2
    assert metrics.ndcg == 0.5  # (1.0 + 0.0) / 2
    assert metrics.context_precision == pytest.approx(0.1)  # (1/5 + 0/5) / 2
    assert metrics.passage_recall == 0.5
    assert metrics.retrieved_tokens == pytest.approx(2.5)  # (3 + 2) / 2


def test_multi_passage_ndcg_and_recall():
    cases = [
        EvaluationCase(question="q", passages=("beta", "gamma"), kind="x"),
    ]
    retriever = FakeRetriever(
        {
            # gamma at rank 1, beta at rank 2 -> both passages found.
            "q": [Document(page_content="gamma text"), Document(page_content="beta text")],
        }
    )
    metrics = make_evaluator().score(retriever, cases, k=5)

    # dcg = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309; idcg over 2 ideal is the same.
    assert metrics.ndcg == pytest.approx(1.0, abs=1e-6)
    assert metrics.hit_rate == 1.0
    assert metrics.mrr == 1.0
    assert metrics.passage_recall == 1.0
    assert metrics.context_precision == pytest.approx(0.4)  # 2 relevant of 5
    assert metrics.retrieved_tokens == pytest.approx(4.0)  # "gamma text" + "beta text"


def test_whitespace_normalisation_matches_across_lines():
    cases = [
        EvaluationCase(question="q", passages=("alpha beta",), kind="x"),
    ]
    retriever = FakeRetriever({"q": [Document(page_content="alpha \n   beta")]})
    metrics = make_evaluator().score(retriever, cases, k=5)
    assert metrics.hit_rate == 1.0


def test_per_query_details_carry_bootstrap_keys():
    cases = [
        EvaluationCase(question="q", passages=("alpha",), kind="x"),
    ]
    retriever = FakeRetriever({"q": [Document(page_content="alpha here")]})
    metrics = make_evaluator().score(retriever, cases, k=5)

    detail = metrics.details[0]
    for key in ("hit", "rr", "ndcg", "context_precision", "passage_recall", "retrieved_tokens"):
        assert key in detail
