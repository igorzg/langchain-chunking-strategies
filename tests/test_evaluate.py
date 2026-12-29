"""Unit tests for the graded evaluation metrics with hand-computed values.

No Ollama, Qdrant or network: the retriever is a stub and the token counter is
deterministic, so every number is exact.
"""

import pytest
from langchain_core.documents import Document

from chunking_core import EvaluationCase, Evaluator, RelevantPassage


class WordCounter:
    """Deterministic token counter: one token per whitespace word."""

    name = "words (test)"

    @staticmethod
    def count(text: str) -> int:
        return len(text.split())


class FakeRetriever:
    def __init__(self, mapping: dict[str, list[Document]]) -> None:
        self._mapping = mapping

    def invoke(self, question: str) -> list[Document]:
        return self._mapping[question]


def make_evaluator() -> Evaluator:
    return Evaluator(token_counter=WordCounter())


def test_graded_hit_and_miss_exact_values():
    cases = [
        EvaluationCase(
            query_id="q1",
            question="q1",
            passages=(RelevantPassage("alpha", grade=3),),
            kind="x",
        ),
        EvaluationCase(
            query_id="q2",
            question="q2",
            passages=(RelevantPassage("beta", grade=3),),
            kind="x",
        ),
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
    assert metrics.recall == 0.5  # (1/1 + 0/1) / 2
    assert metrics.precision == pytest.approx(0.1)  # (1/5 + 0/5) / 2
    assert metrics.mrr == 0.5  # (1/1 + 0) / 2
    # q1: ndcg = 1.0 (gain 3 at rank 1, idcg 3). q2: 0.
    assert metrics.ndcg == 0.5
    assert metrics.map == 0.5  # q1 ap = 1.0, q2 ap = 0
    assert metrics.mean_rank == pytest.approx(3.5)  # (1 + 6) / 2, miss -> k+1 = 6
    assert metrics.retrieved_tokens == pytest.approx(2.5)  # (3 + 2) / 2


def test_graded_ndcg_and_map_hand_computed():
    # Two passages: beta (grade 2) found at rank 1, alpha (grade 3) at rank 3,
    # and a redundant "beta again" at rank 5.
    cases = [
        EvaluationCase(
            query_id="q",
            question="q",
            passages=(RelevantPassage("alpha", grade=3), RelevantPassage("beta", grade=2)),
            kind="x",
        ),
    ]
    retriever = FakeRetriever(
        {
            "q": [
                Document(page_content="beta text"),   # rank 1, beta (relevant)
                Document(page_content="gamma"),       # rank 2, none
                Document(page_content="alpha text"),  # rank 3, alpha (relevant)
                Document(page_content="delta"),       # rank 4, none
                Document(page_content="beta again"),  # rank 5, beta (relevant, redundant)
            ]
        }
    )
    metrics = make_evaluator().score(retriever, cases, k=5)

    assert metrics.hit_rate == 1.0
    assert metrics.recall == 1.0  # both passages found
    assert metrics.precision == pytest.approx(0.6)  # 3 relevant chunks / 5
    assert metrics.mrr == 1.0  # first relevant at rank 1
    # dcg (passages in discovery order, positions 1,2):
    #   2/log2(2) + 3/log2(3) = 2 + 1.8928 = 3.8928
    # idcg = 3/log2(2) + 2/log2(3) = 3 + 1.2619 = 4.2619
    assert metrics.ndcg == pytest.approx(3.892789 / 4.2618595, abs=1e-5)
    # binary chunk-level AP: (1/3) * (1/1 + 2/3 + 3/5)
    assert metrics.map == pytest.approx((1.0 + 2.0 / 3.0 + 3.0 / 5.0) / 3.0, abs=1e-9)
    assert metrics.mean_rank == 1.0
    # tokens: 2 + 1 + 2 + 1 + 2 = 8
    assert metrics.retrieved_tokens == pytest.approx(8.0)


def test_precision_counts_chunks_not_passages():
    # One chunk containing BOTH passages is one relevant chunk, not two.
    cases = [
        EvaluationCase(
            question="q",
            passages=(RelevantPassage("alpha", grade=3), RelevantPassage("beta", grade=2)),
            kind="x",
        ),
    ]
    retriever = FakeRetriever({"q": [Document(page_content="alpha and beta together")]})
    metrics = make_evaluator().score(retriever, cases, k=5)

    assert metrics.recall == 1.0  # both passages found
    assert metrics.precision == pytest.approx(0.2)  # 1 relevant chunk / 5
    assert metrics.map == 1.0  # single relevant chunk at rank 1
    # dcg: both passages at sequential positions 1 and 2 -> 3/1 + 2/1.585 = 4.2619
    # idcg: same -> ndcg = 1.0 (no double-discounting at one rank)
    assert metrics.ndcg == pytest.approx(1.0, abs=1e-6)


def test_miss_contributes_k_plus_one_to_mean_rank():
    cases = [EvaluationCase(query_id="q", question="q", passages=(RelevantPassage("alpha"),), kind="x")]
    retriever = FakeRetriever({"q": [Document(page_content="nothing")]})
    metrics = make_evaluator().score(retriever, cases, k=1)
    assert metrics.hit_rate == 0.0
    assert metrics.mean_rank == 2.0  # k + 1


def test_whitespace_normalisation_matches_across_lines():
    cases = [EvaluationCase(question="q", passages=(RelevantPassage("alpha beta"),), kind="x")]
    retriever = FakeRetriever({"q": [Document(page_content="alpha \n   beta")]})
    assert make_evaluator().score(retriever, cases, k=5).hit_rate == 1.0


def test_score_at_uses_single_retrieval_pass_and_prefixes():
    calls = {"n": 0}

    class CountingRetriever:
        def invoke(self, question):
            calls["n"] += 1
            return [Document(page_content=f"chunk {i}") for i in range(20)]

    cases = [EvaluationCase(question="q", passages=(RelevantPassage("chunk 0"),), kind="x")]
    metrics = make_evaluator().score_at(CountingRetriever(), cases, ks=[1, 3, 5, 10, 20])

    assert calls["n"] == 1  # retrieved once, not once per k
    assert set(metrics) == {1, 3, 5, 10, 20}
    # hit at rank 1 regardless of k
    assert all(m.hit_rate == 1.0 for m in metrics.values())
    # precision falls as k grows: 1/k
    assert metrics[1].precision == pytest.approx(1.0)
    assert metrics[5].precision == pytest.approx(1 / 5)
    assert metrics[20].precision == pytest.approx(1 / 20)


def test_per_query_details_carry_bootstrap_keys():
    cases = [EvaluationCase(question="q", passages=(RelevantPassage("alpha"),), kind="x")]
    retriever = FakeRetriever({"q": [Document(page_content="alpha here")]})
    detail = make_evaluator().score(retriever, cases, k=5).details[0]
    for key in ("hit", "recall", "precision", "rr", "ndcg", "ap", "rank", "retrieved_tokens"):
        assert key in detail


def test_grade_zero_passage_is_not_relevant():
    cases = [
        EvaluationCase(
            query_id="q",
            question="q",
            passages=(
                RelevantPassage("alpha", grade=0),
                RelevantPassage("beta", grade=2),
            ),
            kind="x",
        )
    ]
    retriever = FakeRetriever({"q": [Document(page_content="alpha gamma")]})
    metrics = make_evaluator().score(retriever, cases, k=5)

    # alpha is grade 0 -> not an evidence target, so the chunk is not relevant
    assert metrics.hit_rate == 0.0
    assert metrics.mrr == 0.0
    assert metrics.recall == 0.0
    assert metrics.ndcg == 0.0


def test_grade_zero_excluded_from_recall_denominator():
    cases = [
        EvaluationCase(
            query_id="q",
            question="q",
            passages=(
                RelevantPassage("alpha", grade=0),
                RelevantPassage("beta", grade=3),
            ),
            kind="x",
        )
    ]
    retriever = FakeRetriever({"q": [Document(page_content="beta only")]})
    metrics = make_evaluator().score(retriever, cases, k=5)

    # beta (the only graded passage) was found -> recall 1.0, not 0.5
    assert metrics.hit_rate == 1.0
    assert metrics.recall == 1.0
