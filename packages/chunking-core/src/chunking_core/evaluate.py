"""Evidence-based retrieval scoring.

This is the measurement half of the repository. ``Evaluator`` reads
``data/eval/queries.json``, runs each question past a retriever, and reduces the
results to several metrics that answer different questions:

- **evidence hit rate** — did retrieval surface at least one passage that answers it?
- **MRR** — how high did the first such passage rank?
- **NDCG@k** — how well are the relevant chunks ordered?
- **context precision@k** — what share of the retrieved chunks is relevant?
- **passage recall@k** — were all the required pieces of evidence found?
- **retrieved tokens** — how much text did retrieval spend?

The match is deliberately literal: a chunk is relevant when it contains an
evidence passage verbatim (whitespace-normalised). That is why the first metric
is called *evidence* hit rate — it measures evidence containment, not
question-answering quality. A chunk that contains the passage plus irrelevant
text still counts, and a chunk that answers correctly in different words does
not. Those are known limits of substring scoring, addressed later by
human-validated relevance, not by this module.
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

from .tokenize import TokenCounter

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class EvaluationCase:
    """One question paired with the passages that answer it.

    Attributes:
        question: The query sent to the retriever.
        passages: One or more evidence passages. A chunk counts as relevant
            when it contains any of them. Multiple passages describe a
            question whose answer is spread across chunks.
        kind: Corpus kind this case belongs to, so a strategy is scored only
            on the documents it actually indexed.
        type: Question shape, one of ``single-hop``, ``multi-hop``, ``pronoun``,
            ``table``, ``ambiguous`` or ``negation``.
        split: Which evaluation set this case belongs to: ``dev`` for tuning or
            ``test`` for final reporting.
    """

    question: str
    passages: tuple[str, ...]
    kind: str = ""
    type: str = "single-hop"
    split: str = "dev"


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregate scores for one retriever configuration.

    Attributes:
        hit_rate: Share of queries where any evidence passage appeared in the
            top ``k`` chunks. Answers "did we find it". Label it *evidence hit
            rate*, not retrieval accuracy.
        mrr: Mean reciprocal rank of the first relevant chunk. Answers "how
            high did we rank it".
        ndcg: Normalised discounted cumulative gain at ``k``, rewarding relevant
            chunks ranked early and multiple relevant chunks found.
        context_precision: Share of the retrieved ``k`` chunks that contained
            any evidence passage. Answers "how much of the context is relevant".
        passage_recall: Share of the query's evidence passages that were found
            anywhere in the top ``k``. Answers "did we get all the evidence".
        retrieved_tokens: Average number of tokens returned per query, a proxy
            for the context budget spent.
        queries: Number of cases scored.
        details: Per-query outcomes. Each entry also carries the per-query
            value of every metric under its key (``hit``, ``rr``, ``ndcg``,
            ``context_precision``, ``passage_recall``, ``retrieved_tokens``),
            which ``bootstrap.py`` uses to build confidence intervals.
    """

    hit_rate: float
    mrr: float
    ndcg: float
    context_precision: float
    passage_recall: float
    retrieved_tokens: float
    queries: int
    details: list[dict[str, Any]] = field(default_factory=list)


class Evaluator:
    """Scores a retriever against the evaluation cases."""

    def __init__(
        self, path: str | Path | None = None, token_counter: TokenCounter | None = None
    ) -> None:
        """Initialise the evaluator.

        Args:
            path: Explicit path to the cases file. When omitted, discovery
                applies at ``resolve_path`` time.
            token_counter: Counter used for the retrieved-token metric. Defaults
                to the embedding model's tokenizer; inject a deterministic one
                in tests so token counts do not depend on model downloads.
        """
        self._path = path
        self._counter = token_counter or TokenCounter()

    @property
    def tokenizer_name(self) -> str:
        """Name of the tokenizer used for the retrieved-token metric."""
        return self._counter.name

    @staticmethod
    def normalize(text: str) -> str:
        """Collapse whitespace so a passage matches across line breaks.

        Splitters routinely break a passage over several lines, and a chunk
        keeps those newlines, so an exact substring test would miss matches
        that are really there.

        Args:
            text: Text to normalise.

        Returns:
            The text with every whitespace run reduced to a single space and
            the ends stripped.
        """
        return _WHITESPACE.sub(" ", text).strip()

    def resolve_path(self) -> Path:
        """Locate the evaluation cases file.

        Resolution order: the explicit path given to the constructor, then
        ``CHUNKING_EVAL_FILE``, then a search upwards from the working
        directory and from this module for ``data/eval/queries.json``.

        Returns:
            The resolved path.

        Raises:
            FileNotFoundError: If no cases file can be found.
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

    @staticmethod
    def _extract_passages(item: dict) -> tuple[str, ...]:
        """Read passages from a JSON entry, accepting the old singular form."""
        if "passages" in item:
            return tuple(item["passages"])
        if "passage" in item:
            return (item["passage"],)
        return ()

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
        cases = [
            EvaluationCase(
                question=item["question"],
                passages=self._extract_passages(item),
                kind=item.get("kind", ""),
                type=item.get("type", "single-hop"),
                split=item.get("split", "dev"),
            )
            for item in raw
        ]
        if kinds:
            wanted = {kind.lower() for kind in kinds}
            cases = [case for case in cases if case.kind in wanted]
        if split:
            cases = [case for case in cases if case.split == split]
        return cases

    def score(self, retriever: BaseRetriever, cases: list[EvaluationCase], k: int = 5) -> RetrievalMetrics:
        """Run every case and reduce the results to the metric set.

        Each question is sent to the retriever once. A retrieved chunk is
        *relevant* when it contains any of the case's evidence passages. The
        first relevant rank drives MRR; the full relevant set drives NDCG and
        context precision; the distinct passages found drive recall.

        Every metric is a mean over queries, so the per-query value is stored
        in ``details`` under the metric's key. ``bootstrap.py`` consumes those
        per-query values to produce confidence intervals without re-running
        retrieval.

        Args:
            retriever: Retriever to score. Its ``invoke`` is called once per case.
            cases: Cases to run.
            k: How many chunks per query are retrieved.

        Returns:
            The aggregate metrics. An empty case list yields zeros rather than
            dividing by zero.
        """
        per_query: list[dict[str, Any]] = []

        for case in cases:
            targets = [self.normalize(passage) for passage in case.passages]
            found = retriever.invoke(case.question)[:k]
            found_norm = [self.normalize(doc.page_content) for doc in found]

            relevant_ranks = [
                rank
                for rank, norm in enumerate(found_norm, start=1)
                if any(target in norm for target in targets)
            ]

            hit = 1.0 if relevant_ranks else 0.0
            rr = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0

            dcg = sum(1.0 / math.log2(rank + 1) for rank in relevant_ranks)
            ideal = min(k, len(targets))
            idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
            ndcg = (dcg / idcg) if idcg else 0.0

            precision = len(relevant_ranks) / k

            found_passages = {
                passage
                for passage, target in zip(case.passages, targets)
                if any(target in norm for norm in found_norm)
            }
            recall = len(found_passages) / len(targets)

            tokens = sum(self._counter.count(doc.page_content) for doc in found)

            per_query.append(
                {
                    "question": case.question,
                    "kind": case.kind,
                    "type": case.type,
                    "split": case.split,
                    "relevant_ranks": relevant_ranks,
                    "hit": hit,
                    "rr": rr,
                    "ndcg": ndcg,
                    "context_precision": precision,
                    "passage_recall": recall,
                    "retrieved_tokens": tokens,
                }
            )

        total = len(per_query) or 1

        def mean(key: str) -> float:
            return sum(item[key] for item in per_query) / total

        return RetrievalMetrics(
            hit_rate=mean("hit"),
            mrr=mean("rr"),
            ndcg=mean("ndcg"),
            context_precision=mean("context_precision"),
            passage_recall=mean("passage_recall"),
            retrieved_tokens=mean("retrieved_tokens"),
            queries=len(per_query),
            details=per_query,
        )
