"""Retrieval scoring with graded relevance and standard IR metrics.

``Evaluator`` reads ``data/eval/queries.json`` — a versioned dataset where each
query carries one or more *graded* relevant passages, plus metadata (difficulty,
category, expected answer, answer sources) — runs each question past a retriever,
and reduces the results to the standard information-retrieval metric set.

Metric definitions (passage-level, graded):

- **Hit@K** — share of queries with at least one relevant chunk in the top ``k``.
- **Recall@K** — share of a query's graded passages found anywhere in the top ``k``.
- **Precision@K** — share of the ``k`` chunks that contain a relevant passage (chunk-level).
- **MRR@K** — mean of ``1 / rank`` of the first relevant chunk.
- **NDCG@K** — graded: passages are assigned sequential positions in discovery
  order, gained by grade and discounted by that position, normalised against the
  ideal ranking of the query's passages by grade.
- **MAP@K** — binary chunk-level mean average precision over the relevant chunks.
- **Mean Rank** — average first-relevant rank; a miss contributes ``k + 1``.
- **Retrieved tokens** — average token budget returned per query.

Relevance is still detected by literal containment (a chunk is relevant to a
passage when it contains that passage, whitespace-normalised). The *grades* are
real and feed NDCG/IDCG, but the relevance *labels* are deterministic span
matches, not yet human judgments — see the dataset's provenance note. This is the
one place the framework still leans on exact matching, and it is being replaced by
explicit relevance judgments in the dataset rather than hidden.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.retrievers import BaseRetriever

from .context_quality import ContextQualityScorer
from .tokenize import TokenCounter

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class RelevantPassage:
    """A graded evidence passage for one query.

    Attributes:
        text: The passage. A retrieved chunk is relevant to it when it contains
            this text, whitespace-normalised.
        grade: Relevance grade, 0 = non-relevant, 1 = marginal, 2 = relevant,
            3 = highly relevant. Grades feed NDCG and its ideal ranking.
        id: Stable passage identifier within the dataset, e.g. ``md-dev-001-p1``.
    """

    text: str
    grade: int = 2
    id: str = ""


@dataclass(frozen=True)
class EvaluationCase:
    """One query with its graded relevant passages and provenance.

    Attributes:
        query_id: Stable identifier, unique within the dataset.
        question: The query sent to the retriever.
        passages: The query's graded relevant passages.
        kind: Corpus kind the query targets, used to filter.
        document_type: Document type label (may equal ``kind``).
        difficulty: Coarse difficulty, one of ``easy``, ``medium``, ``hard``.
        category: Query category (``factual``, ``multi-hop``, ``tabular``,
            ``code``, ``negation``, ``coreference``, ``ambiguous``, ...).
        split: ``dev`` for tuning or ``test`` for held-out reporting.
        expected_answer: The known answer (for end-to-end evaluation).
        answer_sources: Source documents the answer draws on.
    """

    query_id: str = ""
    question: str = ""
    passages: tuple[RelevantPassage, ...] = ()
    kind: str = ""
    document_type: str = ""
    difficulty: str = ""
    category: str = ""
    split: str = "dev"
    expected_answer: str = ""
    answer_sources: tuple[str, ...] = ()
    relevant_passage_ids: tuple[str, ...] = ()
    source_document_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregate retrieval scores for one configuration at one ``k``.

    Attributes:
        hit_rate: Hit@k, share of queries with any relevant chunk retrieved.
        recall: Recall@k, share of the query's graded passages found.
        precision: Precision@k, share of the ``k`` chunks that are relevant.
        mrr: Mean reciprocal rank of the first relevant chunk.
        ndcg: Graded normalised discounted cumulative gain at ``k``.
        map: Binary chunk-level mean average precision at ``k``.
        mean_rank: Average first-relevant rank (miss = ``k + 1``).
        retrieved_tokens: Average token budget returned per query.
        context_relevance: Mean share of question content tokens found in the context.
        context_redundancy: Mean pairwise Jaccard between retrieved chunks.
        context_diversity: ``1 - context_redundancy``.
        token_efficiency: Mean share of retrieved tokens in relevant chunks.
        duplicate_context_ratio: Mean share of chunks duplicating an earlier chunk.
        context_completeness: Mean share of expected-answer tokens present in the
            retrieved context ("context coverage").
        queries: Number of cases scored.
        details: Per-query values of each metric, keyed by the per-query name
            (``hit``, ``recall``, ``precision``, ``rr``, ``ndcg``, ``ap``,
            ``rank``, ``retrieved_tokens`` and the context-quality keys), used
            by ``bootstrap.py``.
    """

    hit_rate: float
    recall: float
    precision: float
    mrr: float
    ndcg: float
    map: float
    mean_rank: float
    retrieved_tokens: float
    queries: int
    details: list[dict[str, Any]] = field(default_factory=list)
    context_relevance: float = 0.0
    context_redundancy: float = 0.0
    context_diversity: float = 1.0
    token_efficiency: float = 0.0
    duplicate_context_ratio: float = 0.0
    context_completeness: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return the aggregate metrics as a plain dict (no per-query details)."""
        return {
            "queries": self.queries,
            "hit_rate": self.hit_rate,
            "recall": self.recall,
            "precision": self.precision,
            "mrr": self.mrr,
            "ndcg": self.ndcg,
            "map": self.map,
            "mean_rank": self.mean_rank,
            "retrieved_tokens": self.retrieved_tokens,
            "context_relevance": self.context_relevance,
            "context_redundancy": self.context_redundancy,
            "context_diversity": self.context_diversity,
            "token_efficiency": self.token_efficiency,
            "duplicate_context_ratio": self.duplicate_context_ratio,
            "context_completeness": self.context_completeness,
        }


class Evaluator:
    """Scores a retriever against a versioned, graded evaluation dataset."""

    def __init__(
        self, path: str | Path | None = None, token_counter: TokenCounter | None = None
    ) -> None:
        """Initialise the evaluator.

        Args:
            path: Explicit path to the cases file. When omitted, discovery
                applies at ``resolve_path`` time.
            token_counter: Counter used for the retrieved-token metric. Defaults
                to the embedding model's tokenizer; inject a deterministic one
                in tests.
        """
        self._path = path
        self._counter = token_counter or TokenCounter()
        self._context_quality = ContextQualityScorer()

    @property
    def tokenizer_name(self) -> str:
        """Name of the tokenizer used for the retrieved-token metric."""
        return self._counter.name

    @staticmethod
    def normalize(text: str) -> str:
        """Collapse whitespace so a passage matches across line breaks."""
        return _WHITESPACE.sub(" ", text).strip()

    def resolve_path(self) -> Path:
        """Locate the evaluation dataset.

        Resolution order: explicit path, then ``CHUNKING_EVAL_FILE``, then a
        search upwards for ``data/eval/queries.json``.
        """
        override = self._path or os.environ.get("CHUNKING_EVAL_FILE")
        if override:
            return Path(override).expanduser().resolve()

        for start in (Path.cwd(), Path(__file__).resolve()):
            anchor = start if start.is_dir() else start.parent
            for parent in (anchor, *anchor.parents):
                candidate = parent / "data" / "eval" / "queries.json"
                if candidate.exists():
                    return candidate

        raise FileNotFoundError(
            "could not find data/eval/queries.json; set CHUNKING_EVAL_FILE or run from the repo root"
        )

    @classmethod
    def _passages_from_item(cls, item: dict) -> tuple[RelevantPassage, ...]:
        """Parse the relevant passages from a dataset entry.

        Accepts the current schema (``relevant_passages`` with per-passage
        ``text``/``grade``) and the legacy schema (``passages`` list of strings
        or a single ``passage`` string, both binary, graded as 2).
        """
        if "relevant_passages" in item:
            return tuple(
                RelevantPassage(
                    text=entry["text"],
                    grade=int(entry.get("grade", 2)),
                    id=str(entry.get("id", "")),
                )
                for entry in item["relevant_passages"]
            )
        if "passages" in item:
            return tuple(RelevantPassage(text=text) for text in item["passages"])
        if "passage" in item:
            return (RelevantPassage(text=item["passage"]),)
        return ()

    @classmethod
    def _case_from_item(cls, item: dict, fallback_id: int) -> EvaluationCase:
        """Build an ``EvaluationCase`` from one raw dataset entry."""
        kind = item.get("kind", "")
        return EvaluationCase(
            query_id=item.get("query_id", f"q-{fallback_id}"),
            question=item["question"],
            passages=cls._passages_from_item(item),
            kind=kind,
            document_type=item.get("document_type", kind),
            difficulty=item.get("difficulty", ""),
            category=item.get("category", item.get("type", "factual")),
            split=item.get("split", "dev"),
            expected_answer=item.get("expected_answer", ""),
            answer_sources=tuple(item.get("answer_sources", ())),
            relevant_passage_ids=tuple(item.get("relevant_passage_ids", ())),
            source_document_ids=tuple(item.get("source_document_ids", ())),
        )

    def load(self, kinds: list[str] | None = None, split: str | None = None) -> list[EvaluationCase]:
        """Read the evaluation cases.

        Args:
            kinds: Restrict to cases of these corpus kinds. ``None`` loads all.
            split: Restrict to one split, ``dev`` or ``test``. ``None`` loads
                both — use a held-out split when reporting, not tuning.

        Returns:
            The cases, in file order.
        """
        raw = json.loads(self.resolve_path().read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            entries = raw.get("queries", [])
        else:
            entries = raw

        cases = [self._case_from_item(item, i) for i, item in enumerate(entries, 1)]
        if kinds:
            wanted = {kind.lower() for kind in kinds}
            cases = [case for case in cases if case.kind in wanted]
        if split:
            cases = [case for case in cases if case.split == split]
        return cases

    def score(self, retriever: BaseRetriever, cases: list[EvaluationCase], k: int = 5) -> RetrievalMetrics:
        """Score at a single ``k`` (thin wrapper over ``score_at``)."""
        return self.score_at(retriever, cases, ks=[k])[k]

    def score_at(
        self, retriever: BaseRetriever, cases: list[EvaluationCase], ks: list[int]
    ) -> dict[int, RetrievalMetrics]:
        """Score at several depths with a single retrieval pass.

        The retriever is invoked once per query at ``max(ks)``; each ``k`` is
        then scored on the corresponding prefix, so results are deterministic and
        the retriever is not re-queried.

        Args:
            retriever: Retriever to score. ``invoke`` is called once per case.
            cases: Cases to run.
            ks: Retrieval depths to score, e.g. ``[1, 3, 5, 10, 20]``.

        Returns:
            A mapping of ``k`` to its metrics. An empty case list yields zeroes.
        """
        if not ks:
            return {}
        max_k = max(ks)
        normalized_cases: list[tuple[EvaluationCase, list[str], list[Any]]] = []
        for case in cases:
            docs = retriever.invoke(case.question)[:max_k]
            normalized_cases.append((case, [self.normalize(d.page_content) for d in docs], docs))

        return {k: self._score(normalized_cases, k) for k in ks}

    def _score(
        self,
        normalized_cases: list[tuple[EvaluationCase, list[str], list[Any]]],
        k: int,
    ) -> RetrievalMetrics:
        per_query: list[dict[str, Any]] = []

        for case, found_norm, found_docs in normalized_cases:
            passages = case.passages
            targets = [self.normalize(passage.text) for passage in passages]
            n = len(passages)

            # Truncate to k.
            top_norm = found_norm[:k]
            top_docs = found_docs[:k]

            # Passage-level discovery with bounded, standard metrics.
            # - A chunk is *relevant* (binary) when it contains any passage.
            # - New passages are assigned sequential positions, so graded NDCG
            #   never discounts two passages by the same rank (which would
            #   inflate DCG above IDCG).
            seen: set[str] = set()
            relevant_chunks = 0
            gain_sum = 0.0
            ap_prec_sum = 0.0
            first_rank: int | None = None
            position = 0

            for i, norm in enumerate(top_norm, start=1):
                chunk_relevant = any(target in norm for target in targets)
                if chunk_relevant:
                    relevant_chunks += 1
                    if first_rank is None:
                        first_rank = i
                    # Binary chunk-level average precision.
                    ap_prec_sum += relevant_chunks / i

                for passage, target in zip(passages, targets):
                    if target in norm and target not in seen:
                        seen.add(self.normalize(passage.text))
                        position += 1
                        if position <= k:
                            gain_sum += passage.grade / math.log2(position + 1)

            hit = 1.0 if first_rank is not None else 0.0
            rr = 1.0 / first_rank if first_rank is not None else 0.0
            rank = first_rank if first_rank is not None else k + 1
            precision = relevant_chunks / k if k else 0.0
            recall = len(seen) / n if n else 0.0

            grades_sorted = sorted((p.grade for p in passages), reverse=True)[:k]
            idcg = sum(g / math.log2(i + 1) for i, g in enumerate(grades_sorted, start=1))
            ndcg = (gain_sum / idcg) if idcg else 0.0

            ap = (ap_prec_sum / relevant_chunks) if relevant_chunks else 0.0
            tokens = sum(self._counter.count(doc.page_content) for doc in top_docs)

            quality = self._context_quality.score(
                question=case.question,
                chunks=[doc.page_content for doc in top_docs],
                targets=targets,
                expected_answer=case.expected_answer,
            )

            per_query.append(
                {
                    "query_id": case.query_id,
                    "question": case.question,
                    "kind": case.kind,
                    "difficulty": case.difficulty,
                    "category": case.category,
                    "split": case.split,
                    "hit": hit,
                    "recall": recall,
                    "precision": precision,
                    "rr": rr,
                    "ndcg": ndcg,
                    "ap": ap,
                    "rank": float(rank),
                    "retrieved_tokens": tokens,
                    "context_relevance": quality.context_relevance,
                    "context_redundancy": quality.context_redundancy,
                    "context_diversity": quality.context_diversity,
                    "token_efficiency": quality.token_efficiency,
                    "duplicate_context_ratio": quality.duplicate_context_ratio,
                    "context_completeness": quality.context_completeness,
                }
            )

        total = len(per_query) or 1

        def mean(key: str) -> float:
            return sum(item[key] for item in per_query) / total

        return RetrievalMetrics(
            hit_rate=mean("hit"),
            recall=mean("recall"),
            precision=mean("precision"),
            mrr=mean("rr"),
            ndcg=mean("ndcg"),
            map=mean("ap"),
            mean_rank=mean("rank"),
            retrieved_tokens=mean("retrieved_tokens"),
            context_relevance=mean("context_relevance"),
            context_redundancy=mean("context_redundancy"),
            context_diversity=mean("context_diversity"),
            token_efficiency=mean("token_efficiency"),
            duplicate_context_ratio=mean("duplicate_context_ratio"),
            context_completeness=mean("context_completeness"),
            queries=len(per_query),
            details=per_query,
        )
