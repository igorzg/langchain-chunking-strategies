"""Unit tests for the graded evaluation metrics with hand-computed values.

No Ollama, Qdrant or network: the retriever is a stub and the token counter is
deterministic, so every number is exact.
"""

import math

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
    # 2 credited chunks (rank 1 introduces beta, rank 3 introduces alpha);
    # the rank-5 duplicate of beta earns no additional credit.
    assert metrics.precision == pytest.approx(2 / 5)
    assert metrics.mrr == 1.0  # first relevant at rank 1
    # chunk-level graded NDCG: rank 1 beta (grade 2) + rank 3 alpha (grade 3)
    #   2/log2(2) + 3/log2(4) = 2 + 1.5 = 3.5
    # idcg = 3/log2(2) + 2/log2(3) = 3 + 1.2619 = 4.2619
    assert metrics.ndcg == pytest.approx(3.5 / 4.2618595, abs=1e-5)
    # binary chunk-level AP: credited chunks at ranks 1 and 3
    # ((1/1) + (2/3)) / min(R=2, k=5) = 1.6667 / 2
    assert metrics.map == pytest.approx((1.0 + 2.0 / 3.0) / 2.0, abs=1e-9)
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
    assert metrics.precision == pytest.approx(0.2)  # 1 credited chunk / 5
    # One chunk carries both passages; MAP divides by min(R=2, k=5)=2.
    assert metrics.map == pytest.approx(0.5)
    # Chunk-level NDCG uses the highest new grade in the chunk (3), while the
    # ideal puts each gold passage in its own chunk: 3 + 2/log2(3) = 4.2619.
    assert metrics.ndcg == pytest.approx(3.0 / 4.2618595, abs=1e-6)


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


def _score_one(passages, docs, k=5):
    case = EvaluationCase(query_id="q", question="q", passages=tuple(passages), kind="x")
    return make_evaluator().score(FakeRetriever({"q": docs}), [case], k=k)


def test_ndcg_perfect_ranking_is_one():
    passages = [
        RelevantPassage("alpha", grade=3),
        RelevantPassage("beta", grade=2),
        RelevantPassage("gamma", grade=1),
    ]
    docs = [
        Document(page_content="alpha"),
        Document(page_content="beta"),
        Document(page_content="gamma"),
    ]
    metrics = _score_one(passages, docs)
    assert metrics.ndcg == pytest.approx(1.0)
    assert metrics.map == pytest.approx(1.0)
    assert 0.0 <= metrics.ndcg <= 1.0


def test_ndcg_reversed_ranking_below_one_hand_computed():
    passages = [
        RelevantPassage("alpha", grade=3),
        RelevantPassage("beta", grade=2),
        RelevantPassage("gamma", grade=1),
    ]
    docs = [
        Document(page_content="gamma"),
        Document(page_content="beta"),
        Document(page_content="alpha"),
    ]
    metrics = _score_one(passages, docs)
    idcg = 3 / 1 + 2 / math.log2(3) + 1 / 2
    dcg = 1 / 1 + 2 / math.log2(3) + 3 / 2
    assert metrics.ndcg == pytest.approx(dcg / idcg)
    assert 0.0 < metrics.ndcg < 1.0


def test_ndcg_one_relevant_result_at_rank_two():
    passages = [RelevantPassage("alpha", grade=3)]
    docs = [Document(page_content="noise"), Document(page_content="alpha")]
    metrics = _score_one(passages, docs)
    assert metrics.ndcg == pytest.approx(1 / math.log2(3))
    # AP denominator is R=1; the relevant chunk at rank 2 gives precision 1/2.
    assert metrics.map == pytest.approx(0.5)


def test_ndcg_duplicate_evidence_is_not_double_counted():
    passages = [RelevantPassage("alpha", grade=3)]
    docs = [
        Document(page_content="alpha first copy"),
        Document(page_content="alpha second copy"),
        Document(page_content="alpha third copy"),
    ]
    metrics = _score_one(passages, docs)
    assert metrics.ndcg == pytest.approx(1.0)
    assert metrics.map == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1 / 5)


def test_ndcg_and_map_bound_for_random_orderings():
    import itertools

    passages = [
        RelevantPassage("a", grade=3),
        RelevantPassage("b", grade=2),
        RelevantPassage("c", grade=1),
    ]
    for order in itertools.permutations(["a", "b", "c"]):
        docs = [Document(page_content=text) for text in order]
        metrics = _score_one(passages, docs, k=5)
        assert 0.0 <= metrics.ndcg <= 1.0
        assert 0.0 <= metrics.map <= 1.0


def test_no_relevant_results_gives_zero_metrics():
    passages = [RelevantPassage("alpha", grade=3)]
    docs = [Document(page_content="unrelated"), Document(page_content="also unrelated")]
    metrics = _score_one(passages, docs)
    assert metrics.hit_rate == 0.0
    assert metrics.ndcg == 0.0
    assert metrics.map == 0.0
    assert metrics.precision == 0.0


def test_fewer_than_k_retrieved_is_valid_and_bounded():
    passages = [RelevantPassage("alpha", grade=3), RelevantPassage("beta", grade=2)]
    docs = [Document(page_content="alpha"), Document(page_content="noise")]
    metrics = _score_one(passages, docs, k=5)
    # only alpha (grade 3) found; ideal includes beta (grade 2) as well
    assert metrics.ndcg == pytest.approx(3.0 / (3.0 + 2.0 / math.log2(3)))
    assert metrics.map == pytest.approx(0.5)  # one credited chunk / min(R=2, k=5)
    assert metrics.precision == pytest.approx(1 / 5)


def test_incomplete_retrieval_does_not_get_perfect_map():
    passages = [RelevantPassage("alpha", grade=3), RelevantPassage("beta", grade=2)]
    docs = [Document(page_content="alpha only")]
    metrics = _score_one(passages, docs, k=5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.map == pytest.approx(0.5)
    assert 0.0 <= metrics.map <= 1.0
