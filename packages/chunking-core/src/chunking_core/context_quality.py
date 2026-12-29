"""Context-quality metrics for the retrieved context.

Retrieval metrics say whether the right evidence was found. Context quality asks
how good the *retrieved context as a whole* is: is the retrieved text on-topic,
is it redundant, and how much of the context budget is actually useful?

All measures are lexical and deterministic — token overlap, not embeddings — so
they can be computed per query without a model and any strategy's context is
scored on the same scale.

Definitions (per query, over the top-``k`` retrieved chunks):

- **context_relevance** — share of the question's content tokens that appear
  anywhere in the retrieved context. Low means the context is off-topic.
- **context_redundancy** — mean pairwise Jaccard similarity between chunk token
  sets, ``[0,1]``. Near 1 means the chunks mostly repeat each other.
- **context_diversity** — ``1 - context_redundancy``.
- **token_efficiency** — share of retrieved tokens that live in a chunk
  containing a gold evidence passage. "How much of the context is useful."
- **duplicate_context_ratio** — share of chunks that are near-duplicates
  (Jaccard >= :data:`DUPLICATE_THRESHOLD`) of an earlier retrieved chunk.
- **context_completeness** — share of the expected answer's content tokens that
  appear in the retrieved context ("does the context carry enough to answer?").
  Falls back to the gold evidence passages' tokens when no expected answer is
  given. This is distinct from ``passage_recall`` (binary passage containment):
  completeness is token-level coverage of what an answer would need to say.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

_TOKEN = re.compile(r"[a-z0-9]+")

DUPLICATE_THRESHOLD: float = 0.8


def _normalize(text: str) -> str:
    """Collapse whitespace (mirrors ``Evaluator.normalize`` without the import cycle)."""
    return re.sub(r"\s+", " ", text).strip()


STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "for", "and", "or", "it", "this", "that", "these", "those",
        "what", "which", "who", "when", "where", "how", "does", "do", "did",
        "with", "as", "at", "by", "from", "than", "then",
    }
)


@dataclass(frozen=True)
class ContextQuality:
    """Per-query lexical context-quality measures (all in ``[0,1]``).

    Attributes:
        context_relevance: Share of question content tokens found in the context.
        context_redundancy: Mean pairwise Jaccard between chunk token sets.
        context_diversity: ``1 - context_redundancy``.
        token_efficiency: Share of retrieved tokens in chunks containing gold evidence.
        duplicate_context_ratio: Share of chunks that duplicate an earlier chunk.
        context_completeness: Share of expected-answer content tokens present in
            the retrieved context (or gold evidence tokens when no expected answer).
    """

    context_relevance: float
    context_redundancy: float
    context_diversity: float
    token_efficiency: float
    duplicate_context_ratio: float
    context_completeness: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Return the measures as a plain dict."""
        return {
            "context_relevance": self.context_relevance,
            "context_redundancy": self.context_redundancy,
            "context_diversity": self.context_diversity,
            "token_efficiency": self.token_efficiency,
            "duplicate_context_ratio": self.duplicate_context_ratio,
            "context_completeness": self.context_completeness,
        }


class ContextQualityScorer:
    """Computes :class:`ContextQuality` for one query's retrieved context."""

    @staticmethod
    def tokens(text: str) -> list[str]:
        """Lower-case alphanumeric tokens."""
        return _TOKEN.findall(text.lower())

    @classmethod
    def content_tokens(cls, text: str) -> set[str]:
        """Lower-case tokens with stopwords removed."""
        return {token for token in cls.tokens(text) if token not in STOPWORDS}

    @staticmethod
    def jaccard(a: set[str], b: set[str]) -> float:
        """Jaccard similarity of two token sets (0 when either is empty)."""
        if not a and not b:
            return 0.0
        union = a | b
        return len(a & b) / len(union) if union else 0.0

    def score(
        self,
        *,
        question: str,
        chunks: list[str],
        targets: list[str] | None = None,
        expected_answer: str = "",
    ) -> ContextQuality:
        """Score the retrieved context for one question.

        Args:
            question: The query.
            chunks: Retrieved chunk texts, best first.
            targets: Normalised gold evidence passages. Used by
                ``token_efficiency``; when omitted efficiency is ``0.0``.
            expected_answer: The dataset's expected answer. Used by
                ``context_completeness``; when empty, the gold evidence tokens
                are compared instead.

        Returns:
            The context-quality measures. An empty chunk list yields zeroes.
        """
        if not chunks:
            return ContextQuality(0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

        token_sets = [set(self.tokens(chunk)) for chunk in chunks]

        # Relevance: question content tokens covered anywhere in the context.
        question_tokens = self.content_tokens(question)
        context_tokens = set().union(*token_sets) if token_sets else set()
        relevance = (
            len(question_tokens & context_tokens) / len(question_tokens)
            if question_tokens
            else 0.0
        )

        # Redundancy: mean pairwise Jaccard of chunk token sets.
        if len(token_sets) > 1:
            similarities = [self.jaccard(a, b) for a, b in combinations(token_sets, 2)]
            redundancy = sum(similarities) / len(similarities)
        else:
            redundancy = 0.0

        # Duplicate ratio: chunks near-identical to any earlier chunk.
        duplicates = 0
        for index in range(1, len(token_sets)):
            if any(
                self.jaccard(token_sets[index], token_sets[earlier]) >= DUPLICATE_THRESHOLD
                for earlier in range(index)
            ):
                duplicates += 1
        duplicate_ratio = duplicates / len(token_sets)

        # Token efficiency: share of retrieved tokens in chunks with gold evidence.
        gold = [_normalize(target) for target in (targets or [])]
        total = sum(len(tokens) for tokens in token_sets)
        useful = 0
        for chunk, tokens in zip(chunks, token_sets):
            normalised = _normalize(chunk)
            if any(target in normalised for target in gold):
                useful += len(tokens)
        efficiency = useful / total if total else 0.0

        # Completeness: coverage of the tokens an answer needs to say.
        required = self.content_tokens(expected_answer) if expected_answer else set()
        if not required:
            required = self.content_tokens(" ".join(targets or []))
        completeness = (
            len(required & context_tokens) / len(required) if required else 0.0
        )

        return ContextQuality(
            context_relevance=relevance,
            context_redundancy=redundancy,
            context_diversity=1.0 - redundancy,
            token_efficiency=efficiency,
            duplicate_context_ratio=duplicate_ratio,
            context_completeness=completeness,
        )

