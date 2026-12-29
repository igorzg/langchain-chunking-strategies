"""End-to-end RAG evaluation: retrieval → context → answer → answer checks.

Retrieval metrics answer "was the right evidence found". End-to-end RAG
evaluation answers "did the system produce a good answer from what it found".
This module runs that second stage: take the retrieved chunks, generate an
answer, and score the answer against the expected answer and the evidence.

Because no chat LLM is available in this environment, the default generator is a
deterministic **extractive** baseline: it picks the retrieved sentence that best
matches the question and cites its chunk. The **answer judge** is lexical — it
measures token overlap, not meaning — so the numbers are a deterministic lower
bound, not a claim about a production LLM. An `LLM-as-judge` seam is provided
separately; it is explicitly **not ground truth** and is not run by default.

Metrics (all in ``[0, 1]``):

- **answer_correctness** — token-level F1 between the answer and the dataset's
  ``expected_answer`` (SQuAD-style).
- **answer_completeness** — recall of the expected-answer tokens in the answer.
- **answer_relevance** — share of the question's content tokens present in the
  answer (lexical relevance proxy).
- **faithfulness** — share of answer tokens that appear in the retrieved context
  (lexical grounding proxy).
- **groundedness** — share of answer *sentences* whose tokens are all in the
  retrieved context (stricter than faithfulness).
- **hallucination_rate** / **unsupported_token_ratio** — ``1 - faithfulness``;
  the share of answer tokens not present in the retrieved context. Despite the
  historical field name, this is a lexical diagnostic, not a semantic
  hallucination detector. ``unsupported_token_ratio`` is the preferred name for
  new code; both read the same value.
- **citation_accuracy** — share of cited chunks that actually contain a gold
  evidence passage (0 when the answer cites nothing).
- **retrieval_to_answer_consistency** — share of answer tokens drawn from the
  *gold* evidence passages (as opposed to any retrieved chunk).
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from .evaluate import EvaluationCase, Evaluator

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ContextChunk:
    """One retrieved chunk offered to the generator.

    Attributes:
        chunk_id: Stable identifier (the chunk's ``chunk_id`` metadata when
            present, else a positional fallback).
        text: The chunk text.
    """

    chunk_id: str
    text: str


@dataclass(frozen=True)
class GeneratedAnswer:
    """An answer plus the chunks it cites.

    Attributes:
        text: The generated answer text.
        cited_chunk_ids: Chunk identifiers the answer is attributed to.
    """

    text: str
    cited_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerMetrics:
    """Lexical answer-quality metrics for one query.

    Attributes:
        answer_correctness: Token F1 against the expected answer.
        answer_completeness: Recall of expected-answer tokens.
        answer_relevance: Question content tokens covered by the answer.
        faithfulness: Share of answer tokens found in the retrieved context.
        groundedness: Share of answer sentences fully supported by the context.
        hallucination_rate: ``1 - faithfulness`` (complement).
        citation_accuracy: Share of cited chunks containing gold evidence.
        retrieval_to_answer_consistency: Share of answer tokens drawn from gold
            evidence passages.
    """

    answer_correctness: float
    answer_completeness: float
    answer_relevance: float
    faithfulness: float
    groundedness: float
    hallucination_rate: float
    citation_accuracy: float
    retrieval_to_answer_consistency: float

    @property
    def unsupported_token_ratio(self) -> float:
        """Lexical share of answer tokens missing from the retrieved context."""
        return self.hallucination_rate

    def to_dict(self) -> dict[str, float]:
        """Return the metrics as a plain dict."""
        return {
            "answer_correctness": self.answer_correctness,
            "answer_completeness": self.answer_completeness,
            "answer_relevance": self.answer_relevance,
            "faithfulness": self.faithfulness,
            "groundedness": self.groundedness,
            "hallucination_rate": self.hallucination_rate,
            "citation_accuracy": self.citation_accuracy,
            "retrieval_to_answer_consistency": self.retrieval_to_answer_consistency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnswerMetrics":
        """Rebuild metrics from :meth:`to_dict` output."""
        return cls(**{field_name: data[field_name] for field_name in cls.__dataclass_fields__})


@dataclass(frozen=True)
class RagReport:
    """Aggregate end-to-end RAG metrics over a query set.

    Attributes:
        answer_correctness: Mean answer correctness.
        answer_completeness: Mean answer completeness.
        answer_relevance: Mean answer relevance.
        faithfulness: Mean faithfulness.
        groundedness: Mean groundedness.
        hallucination_rate: Mean hallucination rate.
        citation_accuracy: Mean citation accuracy.
        retrieval_to_answer_consistency: Mean retrieval-to-answer consistency.
        queries: Number of queries evaluated.
        details: Per-query records with the answer, citations and metric values.
    """

    answer_correctness: float
    answer_completeness: float
    answer_relevance: float
    faithfulness: float
    groundedness: float
    hallucination_rate: float
    citation_accuracy: float
    retrieval_to_answer_consistency: float
    queries: int
    details: list[dict[str, Any]] = field(default_factory=list)

    @property
    def unsupported_token_ratio(self) -> float:
        """Lexical share of answer tokens missing from the retrieved context."""
        return self.hallucination_rate

    def to_dict(self) -> dict[str, Any]:
        """Return the report (without per-query details) as a plain dict."""
        return {
            "queries": self.queries,
            "answer_correctness": self.answer_correctness,
            "answer_completeness": self.answer_completeness,
            "answer_relevance": self.answer_relevance,
            "faithfulness": self.faithfulness,
            "groundedness": self.groundedness,
            "hallucination_rate": self.hallucination_rate,
            "citation_accuracy": self.citation_accuracy,
            "retrieval_to_answer_consistency": self.retrieval_to_answer_consistency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], details: list[dict[str, Any]] | None = None) -> "RagReport":
        """Rebuild a report from :meth:`to_dict` output plus its per-query details."""
        return cls(
            queries=int(data.get("queries", 0)),
            answer_correctness=float(data.get("answer_correctness", 0.0)),
            answer_completeness=float(data.get("answer_completeness", 0.0)),
            answer_relevance=float(data.get("answer_relevance", 0.0)),
            faithfulness=float(data.get("faithfulness", 0.0)),
            groundedness=float(data.get("groundedness", 0.0)),
            hallucination_rate=float(data.get("hallucination_rate", 0.0)),
            citation_accuracy=float(data.get("citation_accuracy", 0.0)),
            retrieval_to_answer_consistency=float(data.get("retrieval_to_answer_consistency", 0.0)),
            details=list(details or []),
        )


class AnswerGenerator(ABC):
    """Turns a question and retrieved contexts into an answer."""

    @abstractmethod
    def generate(self, question: str, contexts: list[ContextChunk]) -> GeneratedAnswer:
        """Produce an answer.

        Args:
            question: The query.
            contexts: Retrieved chunks, best first.

        Returns:
            The generated answer and the chunks it cites.
        """


class DeterministicAnswerGenerator(AnswerGenerator):
    """Extractive baseline: picks the best-matching retrieved sentence.

    For each sentence in the retrieved contexts, score it by how many of the
    question's content tokens it contains; pick the highest-scoring sentence
    (earliest wins ties) and cite its chunk. No model, no randomness.
    """

    @staticmethod
    def tokens(text: str) -> list[str]:
        """Lower-case alphanumeric tokens."""
        return _TOKEN.findall(text.lower())

    @classmethod
    def content_tokens(cls, text: str) -> list[str]:
        """Tokens with stopwords removed."""
        return [token for token in cls.tokens(text) if token not in STOPWORDS]

    @staticmethod
    def sentences(text: str) -> list[str]:
        """Split text into sentences on terminal punctuation."""
        return [part for part in _SENTENCE.split(text.strip()) if part]

    def generate(self, question: str, contexts: list[ContextChunk]) -> GeneratedAnswer:
        """Return the retrieved sentence that best matches the question.

        Args:
            question: The query.
            contexts: Retrieved chunks, best first.

        Returns:
            The chosen sentence with its chunk cited, or an empty answer when
            there are no contexts.
        """
        question_tokens = set(self.content_tokens(question))
        best_sentence: str | None = None
        best_chunk: str | None = None
        best_score = -1

        for context in contexts:
            for sentence in self.sentences(context.text):
                score = len(question_tokens & set(self.tokens(sentence)))
                if score > best_score:
                    best_score = score
                    best_sentence = sentence
                    best_chunk = context.chunk_id

        if best_sentence is None:
            return GeneratedAnswer(text="", cited_chunk_ids=())
        return GeneratedAnswer(text=best_sentence, cited_chunk_ids=(best_chunk,))


class ChatAnswerGenerator(AnswerGenerator):
    """Grounded generative answerer backed by any chat model.

    Works with every :class:`~chunking_core.chat.ChatModel` (Ollama,
    OpenAI-compatible, Anthropic) because it only needs ``chat(prompt) -> str``.

    Prompts the model to answer only from the numbered evidence and to cite
    the evidence it used in square brackets (``[1]``). Those markers are parsed
    back into chunk ids and removed from the answer text before scoring, so
    citations do not pollute the token-based metrics.

    Args:
        chat: A chat model (see ``chunking_core.chat`` / ``chunking_core.providers``)
            or any callable taking a prompt and returning the reply text.
    """

    _CITATION = re.compile(r"\[(\d+)\]")

    def __init__(self, chat: Callable[[str], str]) -> None:
        self._chat = chat

    @staticmethod
    def build_prompt(question: str, contexts: list[ContextChunk]) -> str:
        """Build the grounded-answer prompt."""
        evidence = "\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(contexts))
        return (
            "You are answering a question using only the evidence below.\n"
            "Answer concisely in one or two sentences. Cite the evidence number "
            'in square brackets, like [1]. If the evidence does not contain the '
            'answer, say "Not in the provided context."\n\n'
            f"Question: {question}\n"
            f"Evidence:\n{evidence}\n\n"
            "Answer:"
        )

    @classmethod
    def parse_citations(
        cls, text: str, contexts: list[ContextChunk]
    ) -> tuple[str, tuple[str, ...]]:
        """Split a model reply into clean answer text and cited chunk ids.

        Args:
            text: Raw model reply.
            contexts: The chunks the prompt offered, in their numbered order.

        Returns:
            The reply with ``[n]`` markers removed and whitespace collapsed,
            and the chunk ids cited by in-range numbers (deduplicated, in order).
        """
        cited: list[str] = []
        for match in cls._CITATION.findall(text):
            number = int(match)
            if 1 <= number <= len(contexts):
                chunk_id = contexts[number - 1].chunk_id
                if chunk_id not in cited:
                    cited.append(chunk_id)
        cleaned = re.sub(r"\s+", " ", cls._CITATION.sub("", text)).strip()
        return cleaned, tuple(cited)

    def generate(self, question: str, contexts: list[ContextChunk]) -> GeneratedAnswer:
        """Ask the chat model for a grounded answer and parse its citations.

        Args:
            question: The query.
            contexts: Retrieved chunks, best first.

        Returns:
            The generated answer with the chunk ids it cited (empty when there
            are no contexts).
        """
        if not contexts:
            return GeneratedAnswer(text="", cited_chunk_ids=())
        raw = self._chat(self.build_prompt(question, contexts))
        cleaned, cited = self.parse_citations(raw, contexts)
        return GeneratedAnswer(text=cleaned, cited_chunk_ids=cited)


OllamaAnswerGenerator = ChatAnswerGenerator
"""Deprecated alias of :class:`ChatAnswerGenerator` (chat-model agnostic)."""


class AnswerJudge(ABC):
    """Scores an answer against its case, context and expected answer."""

    @abstractmethod
    def judge(
        self,
        case: EvaluationCase,
        answer: GeneratedAnswer,
        contexts: list[ContextChunk],
    ) -> AnswerMetrics:
        """Score one answer.

        Args:
            case: The query with its gold passages and expected answer.
            answer: The generated answer and its citations.
            contexts: The retrieved chunks the answer was generated from.

        Returns:
            The answer metrics.
        """


STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "for", "and", "or", "it", "this", "that", "these", "those",
        "what", "which", "who", "when", "where", "how", "does", "do", "did",
        "with", "as", "at", "by", "from", "that", "than", "then",
    }
)


class DeterministicAnswerJudge(AnswerJudge):
    """Lexical answer judge — a deterministic, model-free lower bound.

    These metrics measure token overlap, not meaning: an answer that is correct
    but phrased differently will score low on ``answer_correctness``, and a
    hallucination that reuses words from the context will score high on
    ``faithfulness``. They are a reproducible baseline, not a substitute for
    a validated judge.
    """

    @staticmethod
    def tokens(text: str) -> list[str]:
        """Lower-case alphanumeric tokens."""
        return _TOKEN.findall(text.lower())

    @classmethod
    def content_tokens(cls, text: str) -> list[str]:
        """Tokens with stopwords removed."""
        return [token for token in cls.tokens(text) if token not in STOPWORDS]

    @staticmethod
    def sentences(text: str) -> list[str]:
        """Split text into sentences on terminal punctuation."""
        return [part for part in _SENTENCE.split(text.strip()) if part]

    def judge(
        self,
        case: EvaluationCase,
        answer: GeneratedAnswer,
        contexts: list[ContextChunk],
    ) -> AnswerMetrics:
        """Score one answer by token overlap.

        Args:
            case: The query with its gold passages and expected answer.
            answer: The generated answer and its citations.
            contexts: The retrieved chunks the answer was generated from.

        Returns:
            The answer metrics.
        """
        answer_tokens = self.tokens(answer.text)
        context_tokens: set[str] = set()
        for context in contexts:
            context_tokens.update(self.tokens(context.text))

        gold_text = " ".join(passage.text for passage in case.passages)
        gold_tokens = set(self.tokens(gold_text))

        expected_tokens = self.tokens(case.expected_answer)

        # Correctness (token F1) and completeness (recall of expected tokens).
        if answer_tokens and expected_tokens:
            answer_counts = Counter(answer_tokens)
            expected_counts = Counter(expected_tokens)
            common = sum((answer_counts & expected_counts).values())
            precision = common / len(answer_tokens)
            recall = common / len(expected_tokens)
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            completeness = recall
        else:
            f1 = 0.0
            completeness = 0.0

        # Relevance: coverage of question content tokens by the answer.
        question_tokens = set(self.content_tokens(case.question)) or set(self.tokens(case.question))
        relevance = (
            len(question_tokens & set(answer_tokens)) / len(question_tokens)
            if question_tokens and answer_tokens
            else 0.0
        )

        # Faithfulness / hallucination / consistency.
        if answer_tokens:
            supported = sum(1 for token in answer_tokens if token in context_tokens)
            faithfulness = supported / len(answer_tokens)
            hallucination_rate = 1.0 - faithfulness
            in_gold = sum(1 for token in answer_tokens if token in gold_tokens)
            consistency = in_gold / len(answer_tokens)
        else:
            faithfulness = 0.0
            hallucination_rate = 0.0
            consistency = 0.0

        # Groundedness: share of sentences fully supported by the context.
        sentences = self.sentences(answer.text)
        if sentences and context_tokens:
            grounded = sum(
                1
                for sentence in sentences
                if (tokens := self.tokens(sentence)) and all(token in context_tokens for token in tokens)
            )
            groundedness = grounded / len(sentences)
        else:
            groundedness = 0.0

        citation_accuracy = self._citation_accuracy(case, answer, contexts)

        return AnswerMetrics(
            answer_correctness=f1,
            answer_completeness=completeness,
            answer_relevance=relevance,
            faithfulness=faithfulness,
            groundedness=groundedness,
            hallucination_rate=hallucination_rate,
            citation_accuracy=citation_accuracy,
            retrieval_to_answer_consistency=consistency,
        )

    @staticmethod
    def _citation_accuracy(
        case: EvaluationCase,
        answer: GeneratedAnswer,
        contexts: list[ContextChunk],
    ) -> float:
        """Share of cited chunks that contain a gold evidence passage."""
        if not answer.cited_chunk_ids:
            return 0.0
        by_id = {context.chunk_id: Evaluator.normalize(context.text) for context in contexts}
        targets = [Evaluator.normalize(passage.text) for passage in case.passages]
        correct = 0
        for chunk_id in answer.cited_chunk_ids:
            text = by_id.get(chunk_id)
            if text is None:
                continue
            if any(target in text for target in targets):
                correct += 1
        return correct / len(answer.cited_chunk_ids)


class RagEvaluator:
    """Runs retrieval → generation → answer judging for each query.

    Args:
        generator: Answer generator. Defaults to the deterministic extractive
            baseline.
        judge: Answer judge. Defaults to the deterministic lexical judge.
    """

    def __init__(
        self,
        *,
        generator: AnswerGenerator | None = None,
        judge: AnswerJudge | None = None,
    ) -> None:
        self.generator = generator or DeterministicAnswerGenerator()
        self.judge = judge or DeterministicAnswerJudge()

    @staticmethod
    def chunk_id(document: Any, index: int) -> str:
        """Stable id for a retrieved document, preferring its ``chunk_id`` metadata."""
        metadata = getattr(document, "metadata", {}) or {}
        if metadata.get("chunk_id"):
            return str(metadata["chunk_id"])
        source = metadata.get("source", "unknown")
        return f"{source}#{index}"

    def evaluate(self, retriever: Any, cases: list[EvaluationCase], k: int = 5) -> RagReport:
        """Evaluate end-to-end answers for a retriever.

        Args:
            retriever: Anything with ``invoke(question)`` returning documents.
            cases: Evaluation cases (each with ``expected_answer`` and gold
                ``passages``).
            k: How many chunks to retrieve per query.

        Returns:
            The aggregate :class:`RagReport`. An empty case list yields zeroes.
        """
        per_query: list[dict[str, Any]] = []

        for case in cases:
            documents = retriever.invoke(case.question)[:k]
            contexts = [
                ContextChunk(chunk_id=self.chunk_id(document, index), text=document.page_content)
                for index, document in enumerate(documents)
            ]
            answer = self.generator.generate(case.question, contexts)
            metrics = self.judge.judge(case, answer, contexts)

            record: dict[str, Any] = {
                "query_id": case.query_id,
                "question": case.question,
                "kind": case.kind,
                "category": case.category,
                "difficulty": case.difficulty,
                "answer": answer.text,
                "cited_chunk_ids": list(answer.cited_chunk_ids),
            }
            record.update(metrics.to_dict())
            per_query.append(record)

        total = len(per_query) or 1

        def mean(field_name: str) -> float:
            return sum(item[field_name] for item in per_query) / total

        return RagReport(
            answer_correctness=mean("answer_correctness"),
            answer_completeness=mean("answer_completeness"),
            answer_relevance=mean("answer_relevance"),
            faithfulness=mean("faithfulness"),
            groundedness=mean("groundedness"),
            hallucination_rate=mean("hallucination_rate"),
            citation_accuracy=mean("citation_accuracy"),
            retrieval_to_answer_consistency=mean("retrieval_to_answer_consistency"),
            queries=len(per_query),
            details=per_query,
        )


@dataclass(frozen=True)
class LLMVerdict:
    """A single LLM-as-judge verdict on a 0-5 scale.

    Attributes:
        faithfulness: How well the answer is supported by the context (0-5).
        completeness: How completely the answer covers the expected answer (0-5).
        relevance: How relevant the answer is to the question (0-5).
    """

    faithfulness: int
    completeness: int
    relevance: int

    @property
    def mean(self) -> float:
        """Average of the three verdict scores."""
        return (self.faithfulness + self.completeness + self.relevance) / 3.0


class LLMJudgePrompt:
    """Builds and parses the rubric prompt for an LLM judge.

    The judge is a *secondary* signal: it is prompt-sensitive, self-reported by
    a model, and must be validated against human labels before it is trusted.
    It is never a ground truth.

    The prompt puts the question, reference answer, model answer and evidence
    first and the rubric last, and uses a 0-5 scale where 0 means wrong or
    missing. That phrasing matters: an instruction-first prompt scored a
    correct answer 1/1/1 with a 3B model, while this wording scored it 5/5/5
    and a missing answer 0/0/5.
    """

    @staticmethod
    def build(
        question: str,
        answer: str,
        contexts: list[ContextChunk],
        expected_answer: str = "",
    ) -> str:
        """Return the judge prompt for one answer."""
        evidence = "\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(contexts))
        return (
            f"Question: {question}\n"
            f"Reference answer: {expected_answer}\n"
            f"Model answer: {answer}\n"
            f"Evidence:\n{evidence}\n\n"
            "Score the model answer on a 0-5 scale. 5 is excellent, 3 is partial, "
            "0 is wrong or missing:\n"
            "- faithfulness: every claim is supported by the evidence\n"
            "- completeness: it covers the reference answer\n"
            "- relevance: it addresses the question\n"
            'Reply with JSON only: {"faithfulness": <0-5>, "completeness": <0-5>, "relevance": <0-5>}'
        )

    @staticmethod
    def parse(response: str) -> LLMVerdict:
        """Parse a JSON verdict from a model response.

        Args:
            response: Raw model text, possibly with surrounding prose.

        Returns:
            The parsed :class:`LLMVerdict`.

        Raises:
            ValueError: If no valid JSON verdict with 0-5 integer scores is found.
        """
        match = re.search(r"\{.*\}", response, re.S)
        if not match:
            raise ValueError("no JSON verdict found in response")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON verdict: {error}") from error
        values = []
        for key in ("faithfulness", "completeness", "relevance"):
            value = data.get(key)
            if not isinstance(value, int) or not 0 <= value <= 5:
                raise ValueError(f"invalid score for {key!r}: {value!r}")
            values.append(value)
        return LLMVerdict(faithfulness=values[0], completeness=values[1], relevance=values[2])


class LLMAnswerJudge:
    """LLM-as-judge seam — requires an injected model callable.

    Args:
        model: A callable taking the prompt string and returning the model's
            text response. Inject an OpenAI/Ollama/other client here; this
            repository runs no model by default because no chat model is
            available in the benchmark environment.
    """

    def __init__(self, model: Callable[[str], str]) -> None:
        self._model = model

    def judge(
        self,
        case: EvaluationCase,
        answer: GeneratedAnswer,
        contexts: list[ContextChunk],
    ) -> LLMVerdict:
        """Ask the model to score an answer.

        Args:
            case: The query (question, expected answer).
            answer: The generated answer.
            contexts: The retrieved chunks.

        Returns:
            The parsed verdict. Judged scores are not ground truth.
        """
        prompt = LLMJudgePrompt.build(
            question=case.question,
            answer=answer.text,
            contexts=contexts,
            expected_answer=case.expected_answer,
        )
        return LLMJudgePrompt.parse(self._model(prompt))


def _aggregate_lexical(details: list[dict[str, Any]]) -> RagReport:
    """Reduce per-query lexical metric dicts to a :class:`RagReport`."""
    total = len(details) or 1

    def mean(field_name: str) -> float:
        return sum(item[field_name] for item in details) / total

    return RagReport(
        answer_correctness=mean("answer_correctness"),
        answer_completeness=mean("answer_completeness"),
        answer_relevance=mean("answer_relevance"),
        faithfulness=mean("faithfulness"),
        groundedness=mean("groundedness"),
        hallucination_rate=mean("hallucination_rate"),
        citation_accuracy=mean("citation_accuracy"),
        retrieval_to_answer_consistency=mean("retrieval_to_answer_consistency"),
        queries=len(details),
        details=details,
    )


@dataclass(frozen=True)
class LLMJudgeReport:
    """Aggregate LLM-as-judge verdicts over a query set, on a 0-5 scale.

    Attributes:
        faithfulness: Mean faithfulness score (0-5): is the answer supported by
            the evidence?
        completeness: Mean completeness score (0-5): does it cover the
            expected answer?
        relevance: Mean relevance score (0-5): does it answer the question?
        mean: Mean of the three dimensions.
        queries: Queries evaluated.
        judged: Queries with a parseable verdict.
        failed: Queries whose verdict could not be parsed (excluded from means).
        model: Judge model identifier, for provenance.
        lexical: Deterministic lexical report for the same answers, when a
            lexical judge was supplied.
        details: Per-query records (answer, citations, verdict or error).
    """

    faithfulness: float
    completeness: float
    relevance: float
    mean: float
    queries: int
    judged: int
    failed: int
    model: str = ""
    lexical: RagReport | None = None
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the aggregate scores as a plain dict (no per-query details)."""
        return {
            "model": self.model,
            "queries": self.queries,
            "judged": self.judged,
            "failed": self.failed,
            "faithfulness": self.faithfulness,
            "completeness": self.completeness,
            "relevance": self.relevance,
            "mean": self.mean,
            "lexical": self.lexical.to_dict() if self.lexical is not None else None,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], details: list[dict[str, Any]] | None = None
    ) -> "LLMJudgeReport":
        """Rebuild an LLM judge report from :meth:`to_dict` output plus details."""
        lexical_data = data.get("lexical")
        lexical = RagReport.from_dict(lexical_data) if lexical_data else None
        return cls(
            faithfulness=float(data.get("faithfulness", 0.0)),
            completeness=float(data.get("completeness", 0.0)),
            relevance=float(data.get("relevance", 0.0)),
            mean=float(data.get("mean", 0.0)),
            queries=int(data.get("queries", 0)),
            judged=int(data.get("judged", 0)),
            failed=int(data.get("failed", 0)),
            model=str(data.get("model", "")),
            lexical=lexical,
            details=list(details or []),
        )


class LLMJudgeEvaluator:
    """End-to-end evaluation scored by an LLM-as-judge.

    For each query it retrieves the top ``k`` chunks, generates an answer with
    the configured generator, asks the LLM judge for a 0-5 verdict, and — when
    a lexical judge is supplied — also computes the deterministic metrics on
    the same answer (so the two judge types can be compared without generating
    twice).

    Args:
        generator: Answer generator. Defaults to the extractive baseline; pass
            ``OllamaAnswerGenerator`` for a generative model.
        judge: The LLM judge (e.g. ``LLMAnswerJudge``).
        model: Judge model identifier recorded in the report.
        lexical_judge: Optional deterministic judge for a lexical comparison.
    """

    def __init__(
        self,
        *,
        generator: AnswerGenerator | None = None,
        judge: LLMAnswerJudge | None = None,
        model: str = "",
        lexical_judge: DeterministicAnswerJudge | None = None,
    ) -> None:
        if judge is None:
            raise ValueError("LLMJudgeEvaluator requires an LLM judge")
        self.generator = generator or DeterministicAnswerGenerator()
        self.judge = judge
        self.model = model
        self.lexical_judge = lexical_judge

    def evaluate(self, retriever: Any, cases: list[EvaluationCase], k: int = 5) -> LLMJudgeReport:
        """Run every case through retrieval, generation and LLM judging.

        A verdict that fails to parse is recorded as an error and excluded
        from the means; the count is reported as ``failed``.

        Args:
            retriever: Anything with ``invoke(question)`` returning documents.
            cases: Evaluation cases.
            k: How many chunks to retrieve per query.

        Returns:
            The aggregate :class:`LLMJudgeReport`.
        """
        per_query: list[dict[str, Any]] = []
        lexical_records: list[dict[str, Any]] = []

        for case in cases:
            documents = retriever.invoke(case.question)[:k]
            contexts = [
                ContextChunk(chunk_id=RagEvaluator.chunk_id(document, index), text=document.page_content)
                for index, document in enumerate(documents)
            ]
            answer = self.generator.generate(case.question, contexts)

            record: dict[str, Any] = {
                "query_id": case.query_id,
                "question": case.question,
                "kind": case.kind,
                "category": case.category,
                "difficulty": case.difficulty,
                "answer": answer.text,
                "cited_chunk_ids": list(answer.cited_chunk_ids),
            }
            try:
                verdict = self.judge.judge(case, answer, contexts)
            except ValueError as error:
                record["error"] = str(error)
            else:
                record["faithfulness"] = verdict.faithfulness
                record["completeness"] = verdict.completeness
                record["relevance"] = verdict.relevance
                record["mean"] = verdict.mean

            if self.lexical_judge is not None:
                metrics = self.lexical_judge.judge(case, answer, contexts)
                record["lexical"] = metrics.to_dict()
                lexical_records.append(
                    {"query_id": case.query_id, "question": case.question, **metrics.to_dict()}
                )

            per_query.append(record)

        judged = [record for record in per_query if "error" not in record]
        count = len(judged) or 1

        def mean(field_name: str) -> float:
            return sum(record[field_name] for record in judged) / count

        lexical = _aggregate_lexical(lexical_records) if lexical_records else None

        return LLMJudgeReport(
            faithfulness=mean("faithfulness"),
            completeness=mean("completeness"),
            relevance=mean("relevance"),
            mean=sum(record["mean"] for record in judged) / count,
            queries=len(per_query),
            judged=len(judged),
            failed=len(per_query) - len(judged),
            model=self.model,
            lexical=lexical,
            details=per_query,
        )
