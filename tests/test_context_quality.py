"""Unit tests for lexical context-quality metrics."""

import pytest

from chunking_core import ContextQuality, ContextQualityScorer


def test_empty_context_is_degenerate():
    quality = ContextQualityScorer().score(question="anything", chunks=[], targets=[])
    assert quality.context_relevance == 0.0
    assert quality.context_redundancy == 0.0
    assert quality.context_diversity == 1.0
    assert quality.token_efficiency == 0.0
    assert quality.duplicate_context_ratio == 0.0


def test_relevance_is_question_token_coverage():
    scorer = ContextQualityScorer()
    quality = scorer.score(
        question="When are invoices due?",
        chunks=["Invoices are due fourteen days after issuance."],
        targets=[],
    )
    # content tokens of the question: invoices, due -> both in the chunk
    assert quality.context_relevance == pytest.approx(1.0)


def test_redundancy_and_duplicate_ratio_on_identical_chunks():
    scorer = ContextQualityScorer()
    chunk = "Invoices are due fourteen days after issuance."
    quality = scorer.score(question="invoices due", chunks=[chunk, chunk, chunk], targets=[])
    assert quality.context_redundancy == pytest.approx(1.0)
    assert quality.context_diversity == pytest.approx(0.0)
    assert quality.duplicate_context_ratio == pytest.approx(2 / 3)


def test_redundancy_is_zero_for_disjoint_chunks():
    scorer = ContextQualityScorer()
    quality = scorer.score(
        question="q",
        chunks=["alpha beta gamma", "delta epsilon zeta"],
        targets=[],
    )
    assert quality.context_redundancy == pytest.approx(0.0)
    assert quality.context_diversity == pytest.approx(1.0)
    assert quality.duplicate_context_ratio == 0.0


def test_jaccard_similarity():
    assert ContextQualityScorer.jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert ContextQualityScorer.jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert ContextQualityScorer.jaccard(set(), {"a"}) == 0.0
    assert ContextQualityScorer.jaccard(set(), set()) == 0.0


def test_token_efficiency_measures_share_in_gold_chunks():
    scorer = ContextQualityScorer()
    chunks = [
        "Invoices are due fourteen days after issuance.",  # gold: 7 words
        "Refunds take five business days to arrive.",  # not gold: 7 words
    ]
    quality = scorer.score(
        question="invoices due",
        chunks=chunks,
        targets=["due fourteen days after issuance"],
    )
    assert quality.token_efficiency == pytest.approx(7 / 14)


def test_token_efficiency_zero_without_targets():
    quality = ContextQualityScorer().score(question="q", chunks=["a b c"], targets=[])
    assert quality.token_efficiency == 0.0


def test_context_quality_to_dict_roundtrip_keys():
    quality = ContextQuality(0.1, 0.2, 0.8, 0.3, 0.4)
    assert set(quality.to_dict()) == {
        "context_relevance",
        "context_redundancy",
        "context_diversity",
        "token_efficiency",
        "duplicate_context_ratio",
    }
