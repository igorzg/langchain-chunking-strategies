"""Offline tests for the Ollama chat client and the LLM judge plumbing."""

import httpx
import pytest
from langchain_core.documents import Document

from chunking_core import (
    ContextChunk,
    DeterministicAnswerJudge,
    EvaluationCase,
    LLMAnswerJudge,
    LLMJudgeEvaluator,
    LLMJudgeReport,
    OllamaAnswerGenerator,
    OllamaChat,
    RelevantPassage,
)


class FakeResponse:
    def __init__(self, content="", payload=None):
        self._content = content
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        if self._payload is not None:
            return self._payload
        return {"message": {"content": self._content}}


def test_ollama_chat_posts_prompt_and_returns_content():
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse("the reply")

    chat = OllamaChat(model="mymodel", base_url="http://localhost:11434/", post=fake_post)
    assert chat.complete("hello") == "the reply"

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["json"]["model"] == "mymodel"
    assert captured["json"]["messages"] == [{"role": "user", "content": "hello"}]
    assert captured["json"]["stream"] is False
    assert captured["json"]["options"]["temperature"] == 0.0
    assert captured["timeout"] == 180.0


def test_ollama_chat_is_callable():
    chat = OllamaChat(model="m", post=lambda url, json, timeout: FakeResponse("ok"))
    assert chat("hello") == "ok"


def test_ollama_chat_retries_transient_errors():
    attempts = {"n": 0}

    def flaky_post(url, json, timeout):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectError("connection refused")
        return FakeResponse("recovered")

    chat = OllamaChat(model="m", retries=2, post=flaky_post)
    assert chat.complete("hi") == "recovered"
    assert attempts["n"] == 3


def test_ollama_chat_raises_after_retries_exhausted():
    def always_fails(url, json, timeout):
        raise httpx.ConnectError("down")

    chat = OllamaChat(model="m", retries=2, post=always_fails)
    with pytest.raises(RuntimeError):
        chat.complete("hi")


def test_ollama_chat_raises_on_missing_message_key():
    chat = OllamaChat(
        model="m", retries=0, post=lambda url, json, timeout: FakeResponse(payload={"unexpected": True})
    )
    with pytest.raises(RuntimeError):
        chat.complete("hi")


def make_contexts():
    return [
        ContextChunk("handbook.md:00000:aaa", "Invoices are due fourteen days after issuance."),
        ContextChunk("handbook.md:00001:bbb", "Refunds take five business days."),
    ]


def test_generator_prompt_numbers_the_evidence():
    prompt = OllamaAnswerGenerator.build_prompt("When are invoices due?", make_contexts())
    assert "[1] Invoices are due fourteen days after issuance." in prompt
    assert "[2] Refunds take five business days." in prompt
    assert "When are invoices due?" in prompt


def test_generator_parses_citations_and_strips_markers():
    answer = OllamaAnswerGenerator(
        lambda prompt: "[1] Invoices are due fourteen days after issuance."
    ).generate("When are invoices due?", make_contexts())

    assert answer.text == "Invoices are due fourteen days after issuance."
    assert answer.cited_chunk_ids == ("handbook.md:00000:aaa",)


def test_generator_ignores_out_of_range_and_deduplicates_citations():
    answer = OllamaAnswerGenerator(lambda prompt: "Answer [2] more [2] [9] and [1].").generate(
        "q", make_contexts()
    )
    assert answer.cited_chunk_ids == ("handbook.md:00001:bbb", "handbook.md:00000:aaa")
    assert "[2]" not in answer.text and "[9]" not in answer.text


def test_generator_with_no_contexts_returns_empty_without_calling_model():
    called = {"n": 0}

    def chat(prompt):
        called["n"] += 1
        return "should not be called"

    answer = OllamaAnswerGenerator(chat).generate("q", [])
    assert answer.text == ""
    assert answer.cited_chunk_ids == ()
    assert called["n"] == 0


class StaticRetriever:
    def __init__(self, documents):
        self.documents = documents

    def invoke(self, question):
        return list(self.documents)


def make_case():
    return EvaluationCase(
        query_id="md-dev-001",
        question="When are invoices due?",
        passages=(RelevantPassage("due fourteen days after issuance", grade=3),),
        expected_answer="fourteen days after issuance",
    )


def make_documents():
    return [
        Document(
            page_content="Invoices are due fourteen days after issuance.",
            metadata={"chunk_id": "handbook.md:00000:aaa"},
        )
    ]


def test_llm_judge_evaluator_aggregates_verdicts_and_lexical():
    judge = LLMAnswerJudge(
        lambda prompt: '{"faithfulness": 5, "completeness": 4, "relevance": 4}'
    )
    evaluator = LLMJudgeEvaluator(
        generator=OllamaAnswerGenerator(
            lambda prompt: "[1] Invoices are due fourteen days after issuance."
        ),
        judge=judge,
        model="test-model",
        lexical_judge=DeterministicAnswerJudge(),
    )
    report = evaluator.evaluate(StaticRetriever(make_documents()), [make_case()], k=5)

    assert report.queries == 1
    assert report.judged == 1
    assert report.failed == 0
    assert report.model == "test-model"
    assert report.faithfulness == 5.0
    assert report.completeness == 4.0
    assert report.relevance == 4.0
    assert report.mean == pytest.approx(13 / 3)
    assert report.details[0]["answer"] == "Invoices are due fourteen days after issuance."
    assert report.lexical is not None
    assert report.lexical.queries == 1
    assert report.lexical.faithfulness == pytest.approx(1.0)


def test_llm_judge_evaluator_counts_parse_failures():
    judge = LLMAnswerJudge(lambda prompt: "I think it was pretty good, maybe 4/5")
    evaluator = LLMJudgeEvaluator(
        generator=OllamaAnswerGenerator(
            lambda prompt: "Invoices are due fourteen days after issuance."
        ),
        judge=judge,
        model="m",
    )
    report = evaluator.evaluate(StaticRetriever(make_documents()), [make_case()], k=5)

    assert report.queries == 1
    assert report.judged == 0
    assert report.failed == 1
    assert report.mean == 0.0
    assert "error" in report.details[0]


def test_llm_judge_report_to_dict_includes_lexical_none():
    report = LLMJudgeReport(
        faithfulness=4.0,
        completeness=3.0,
        relevance=5.0,
        mean=4.0,
        queries=1,
        judged=1,
        failed=0,
        model="m",
    )
    payload = report.to_dict()
    assert payload["model"] == "m"
    assert payload["lexical"] is None
    assert payload["faithfulness"] == 4.0


def test_ollama_chat_uses_bounded_backoff_between_retries():
    sleeps = []
    attempts = {"n": 0}

    def flaky(url, json, timeout):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectError("x")
        return FakeResponse("ok")

    chat = OllamaChat(
        model="m", retries=2, backoff=0.5, post=flaky, sleep=sleeps.append
    )
    assert chat.complete("hi") == "ok"
    assert sleeps == [0.5, 1.0]


def test_ollama_chat_backoff_is_capped():
    sleeps = []

    def always_fails(url, json, timeout):
        raise httpx.ConnectError("down")

    chat = OllamaChat(
        model="m", retries=5, backoff=5.0, post=always_fails, sleep=sleeps.append
    )
    with pytest.raises(RuntimeError):
        chat.complete("hi")
    assert sleeps == [5.0, 8.0, 8.0, 8.0, 8.0]
