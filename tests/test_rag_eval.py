"""Unit tests for end-to-end RAG evaluation (offline, deterministic)."""

import pytest
from langchain_core.documents import Document

from chunking_core import (
    AnswerMetrics,
    ContextChunk,
    DeterministicAnswerGenerator,
    DeterministicAnswerJudge,
    EvaluationCase,
    GeneratedAnswer,
    LLMAnswerJudge,
    LLMJudgePrompt,
    LLMVerdict,
    RagEvaluator,
    RagReport,
    RelevantPassage,
)


def make_case(
    question="When are invoices due?",
    passage="due fourteen days after issuance",
    expected="fourteen days after issuance",
):
    return EvaluationCase(
        query_id="md-dev-001",
        question=question,
        passages=(RelevantPassage(passage, grade=3),),
        expected_answer=expected,
    )


def make_context(text="Invoices are generated on the first day of each calendar month and are due fourteen days after issuance.", chunk_id="c1"):
    return ContextChunk(chunk_id=chunk_id, text=text)


def test_tokens_and_sentences_helpers():
    assert DeterministicAnswerJudge.tokens("Hello, World 123!") == ["hello", "world", "123"]
    assert DeterministicAnswerJudge.content_tokens("What is the invoice?") == ["invoice"]
    assert DeterministicAnswerJudge.sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_answer_metrics_on_supported_answer():
    case = make_case()
    contexts = [make_context()]
    answer = GeneratedAnswer("Invoices are due fourteen days after issuance.", ("c1",))

    metrics = DeterministicAnswerJudge().judge(case, answer, contexts)

    # answer tokens 7, expected 4, common 4
    assert metrics.answer_completeness == pytest.approx(1.0)
    assert metrics.answer_correctness == pytest.approx(8 / 11)  # F1 of 4/7 precision and 1.0 recall
    assert metrics.answer_relevance == pytest.approx(1.0)
    assert metrics.faithfulness == pytest.approx(1.0)
    assert metrics.hallucination_rate == pytest.approx(0.0)
    assert metrics.groundedness == pytest.approx(1.0)
    assert metrics.citation_accuracy == pytest.approx(1.0)
    assert metrics.retrieval_to_answer_consistency == pytest.approx(5 / 7)


def test_answer_metrics_on_hallucinated_answer():
    case = make_case()
    contexts = [make_context("Invoices are due fourteen days after issuance.", "c1")]
    answer = GeneratedAnswer("Refunds are processed within two business days.", ("c1",))

    metrics = DeterministicAnswerJudge().judge(case, answer, contexts)

    # tokens: refunds are processed within two business days -> 7
    # supported by context: are, days -> 2
    assert metrics.faithfulness == pytest.approx(2 / 7)
    assert metrics.hallucination_rate == pytest.approx(5 / 7)
    assert metrics.unsupported_token_ratio == pytest.approx(5 / 7)
    # gold tokens: due, fourteen, days, after, issuance -> only "days" present
    assert metrics.retrieval_to_answer_consistency == pytest.approx(1 / 7)
    assert metrics.groundedness == pytest.approx(0.0)
    # expected common: "days" (1); precision 1/7, recall 1/4
    assert metrics.answer_completeness == pytest.approx(1 / 4)
    assert metrics.answer_correctness == pytest.approx(2 / 11)
    assert metrics.answer_relevance == pytest.approx(0.0)


def test_uncited_answer_scores_zero_citation_accuracy():
    case = make_case()
    answer = GeneratedAnswer("Invoices are due fourteen days after issuance.", ())
    metrics = DeterministicAnswerJudge().judge(case, answer, [make_context()])
    assert metrics.citation_accuracy == 0.0


def test_citation_accuracy_zero_for_unknown_chunk():
    case = make_case()
    answer = GeneratedAnswer("anything", ("missing-id",))
    metrics = DeterministicAnswerJudge().judge(case, answer, [make_context()])
    assert metrics.citation_accuracy == 0.0


def test_empty_answer_yields_zeroes():
    case = make_case()
    metrics = DeterministicAnswerJudge().judge(case, GeneratedAnswer("", ()), [make_context()])
    assert metrics.answer_correctness == 0.0
    assert metrics.faithfulness == 0.0
    assert metrics.hallucination_rate == 0.0
    assert metrics.groundedness == 0.0


def test_groundedness_requires_every_sentence_supported():
    case = make_case()
    contexts = [make_context("Invoices are due fourteen days after issuance.")]
    # first sentence supported, second sentence not
    answer = GeneratedAnswer(
        "Invoices are due fourteen days after issuance. This is unrelated filler text.",
        ("c1",),
    )
    metrics = DeterministicAnswerJudge().judge(case, answer, contexts)
    assert metrics.groundedness == pytest.approx(0.5)
    assert metrics.faithfulness < 1.0


def test_generator_picks_best_matching_sentence_and_cites_chunk():
    contexts = [
        ContextChunk(
            "c1",
            "Invoices are due fourteen days after issuance. Payments are processed through Stripe.",
        ),
        ContextChunk("c2", "Refunds are issued within five business days."),
    ]
    answer = DeterministicAnswerGenerator().generate("When are invoices due?", contexts)
    assert answer.text == "Invoices are due fourteen days after issuance."
    assert answer.cited_chunk_ids == ("c1",)


def test_generator_with_no_contexts_returns_empty_answer():
    answer = DeterministicAnswerGenerator().generate("anything", [])
    assert answer == GeneratedAnswer("", ())


class StaticRetriever:
    def __init__(self, documents):
        self.documents = documents

    def invoke(self, question):
        return list(self.documents)


def test_rag_evaluator_aggregates_over_queries():
    case_a = make_case("When are invoices due?", "due fourteen days after issuance", "fourteen days after issuance")
    case_b = EvaluationCase(
        query_id="md-dev-002",
        question="What status code is returned when a client bursts?",
        passages=(RelevantPassage("throttled with an HTTP 429 response", grade=3),),
        expected_answer="HTTP 429 response",
    )
    document = Document(
        page_content="Invoices are due fourteen days after issuance. Burst traffic is throttled with an HTTP 429 response.",
        metadata={"chunk_id": "chunk-1"},
    )
    report = RagEvaluator().evaluate(StaticRetriever([document]), [case_a, case_b], k=5)

    assert isinstance(report, RagReport)
    assert report.queries == 2
    assert len(report.details) == 2
    assert report.details[0]["answer"] == "Invoices are due fourteen days after issuance."
    assert report.details[0]["cited_chunk_ids"] == ["chunk-1"]
    assert 0.0 <= report.answer_correctness <= 1.0
    assert 0.0 <= report.faithfulness <= 1.0


def test_chunk_id_prefers_metadata_and_falls_back():
    doc = Document(page_content="x", metadata={"chunk_id": "handbook.md:00001:abc123"})
    assert RagEvaluator.chunk_id(doc, 0) == "handbook.md:00001:abc123"
    plain = Document(page_content="x", metadata={"source": "handbook.md"})
    assert RagEvaluator.chunk_id(plain, 2) == "handbook.md#2"


def test_rag_report_to_dict_and_empty_cases():
    report = RagEvaluator().evaluate(StaticRetriever([]), [], k=5)
    assert report.queries == 0
    payload = report.to_dict()
    assert set(payload) == {
        "queries",
        "answer_correctness",
        "answer_completeness",
        "answer_relevance",
        "faithfulness",
        "groundedness",
        "hallucination_rate",
        "citation_accuracy",
        "retrieval_to_answer_consistency",
    }


def test_answer_metrics_roundtrip():
    metrics = AnswerMetrics(
        answer_correctness=0.5,
        answer_completeness=0.4,
        answer_relevance=0.3,
        faithfulness=0.8,
        groundedness=0.6,
        hallucination_rate=0.2,
        citation_accuracy=1.0,
        retrieval_to_answer_consistency=0.7,
    )
    assert AnswerMetrics.from_dict(metrics.to_dict()) == metrics


def test_llm_judge_prompt_build_contains_parts():
    prompt = LLMJudgePrompt.build(
        question="When are invoices due?",
        answer="Fourteen days.",
        contexts=[make_context("Invoices are due fourteen days after issuance.")],
        expected_answer="fourteen days after issuance",
    )
    assert "When are invoices due?" in prompt
    assert "Reference answer: fourteen days after issuance" in prompt
    assert "Model answer: Fourteen days." in prompt
    assert "[1] Invoices are due fourteen days after issuance." in prompt
    assert "faithfulness" in prompt and "completeness" in prompt and "relevance" in prompt
    assert "0-5" in prompt


def test_llm_judge_prompt_parse_valid_json():
    verdict = LLMJudgePrompt.parse('Here you go: {"faithfulness": 4, "completeness": 5, "relevance": 3}')
    assert verdict == LLMVerdict(faithfulness=4, completeness=5, relevance=3)
    assert verdict.mean == pytest.approx(4.0)


def test_llm_judge_prompt_parse_accepts_zero():
    verdict = LLMJudgePrompt.parse('{"faithfulness": 0, "completeness": 0, "relevance": 5}')
    assert verdict == LLMVerdict(faithfulness=0, completeness=0, relevance=5)


def test_llm_judge_prompt_parse_rejects_invalid():
    with pytest.raises(ValueError):
        LLMJudgePrompt.parse("no json here")
    with pytest.raises(ValueError):
        LLMJudgePrompt.parse('{"faithfulness": 9, "completeness": 5, "relevance": 3}')
    with pytest.raises(ValueError):
        LLMJudgePrompt.parse('{"faithfulness": 4}')


def test_llm_answer_judge_calls_injected_model():
    calls = []

    def fake_model(prompt):
        calls.append(prompt)
        return '{"faithfulness": 5, "completeness": 4, "relevance": 5}'

    judge = LLMAnswerJudge(fake_model)
    verdict = judge.judge(make_case(), GeneratedAnswer("answer", ("c1",)), [make_context()])

    assert verdict == LLMVerdict(faithfulness=5, completeness=4, relevance=5)
    assert len(calls) == 1
    assert "When are invoices due?" in calls[0]


def test_rag_report_from_dict_roundtrip():
    from chunking_core import RagReport

    report = RagReport(
        answer_correctness=0.5, answer_completeness=0.4, answer_relevance=0.3,
        faithfulness=0.8, groundedness=0.6, hallucination_rate=0.2,
        citation_accuracy=1.0, retrieval_to_answer_consistency=0.7,
        queries=1, details=[{"question": "q"}],
    )
    restored = RagReport.from_dict(report.to_dict(), report.details)
    assert restored.answer_correctness == 0.5
    assert restored.queries == 1
    assert restored.details == [{"question": "q"}]


def test_llm_judge_report_from_dict_roundtrip():
    from chunking_core import LLMJudgeReport

    report = LLMJudgeReport(
        faithfulness=4.0, completeness=3.0, relevance=5.0, mean=4.0,
        queries=1, judged=1, failed=0, model="m", details=[{"q": 1}],
    )
    restored = LLMJudgeReport.from_dict(report.to_dict(), report.details)
    assert restored.mean == 4.0
    assert restored.model == "m"
    assert restored.details == [{"q": 1}]
