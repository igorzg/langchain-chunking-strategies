"""Hit rate and MRR scoring against the evaluation cases.

This is the measurement half of the repository. ``Evaluator`` reads
``data/eval/queries.json``, runs each question past a retriever, and reduces
the results to two numbers: whether the answer was found at all, and how high
up the result list it appeared.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.retrievers import BaseRetriever

_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class EvaluationCase:
    """One question paired with the passage that answers it.

    Attributes:
        question: The query sent to the retriever.
        passage: A substring of the correct chunk. The case counts as a hit
            when this appears in a retrieved chunk.
        kind: Corpus kind this case belongs to, used to keep a strategy
            scoring only the documents it actually indexed.
    """

    question: str
    passage: str
    kind: str = ""


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregate scores for one retriever configuration.

    Attributes:
        hit_rate: Share of queries whose passage appeared in the top ``k``.
            Answers "did we find it".
        mrr: Mean reciprocal rank of the first correct chunk, averaging
            ``1 / rank`` over all queries. Answers "how high did we rank it".
        queries: Number of cases scored.
        details: Per-query outcome, for debugging a low score.
    """

    hit_rate: float
    mrr: float
    queries: int
    details: list[dict[str, Any]] = field(default_factory=list)


class Evaluator:
    """Scores a retriever: hit rate is "did we find it", MRR is "how high did we rank it"."""

    def __init__(self, path: str | Path | None = None) -> None:
        """Initialise the evaluator.

        Args:
            path: Explicit path to the cases file. When omitted, discovery
                applies at ``resolve_path`` time.
        """
        self._path = path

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

    def load(self, kinds: list[str] | None = None) -> list[EvaluationCase]:
        """Read the evaluation cases.

        Args:
            kinds: Restrict to cases of these corpus kinds. ``None`` loads all.

        Returns:
            The cases, in file order.
        """
        raw = json.loads(self.resolve_path().read_text(encoding="utf-8"))
        cases = [
            EvaluationCase(question=item["question"], passage=item["passage"], kind=item.get("kind", ""))
            for item in raw
        ]
        if kinds:
            wanted = {kind.lower() for kind in kinds}
            cases = [case for case in cases if case.kind in wanted]
        return cases

    def score(self, retriever: BaseRetriever, cases: list[EvaluationCase], k: int = 5) -> RetrievalMetrics:
        """Run every case and reduce the results to hit rate and MRR.

        Each question is sent to the retriever once. The first retrieved chunk
        containing the case's passage decides the rank; later chunks are
        ignored, so a passage appearing twice cannot double-count.

        Args:
            retriever: Retriever to score. Its ``invoke`` is called once per case.
            cases: Cases to run.
            k: How many chunks per query count as a hit.

        Returns:
            The aggregate metrics. An empty case list yields zeros rather than
            dividing by zero.
        """
        hits = 0
        reciprocal_rank = 0.0
        details: list[dict[str, Any]] = []

        for case in cases:
            target = self.normalize(case.passage)
            found = retriever.invoke(case.question)[:k]
            rank = next(
                (
                    rank
                    for rank, doc in enumerate(found, start=1)
                    if target in self.normalize(doc.page_content)
                ),
                None,
            )
            if rank is not None:
                hits += 1
                reciprocal_rank += 1 / rank
            details.append({"question": case.question, "kind": case.kind, "rank": rank})

        total = len(cases) or 1
        return RetrievalMetrics(
            hit_rate=hits / total,
            mrr=reciprocal_rank / total,
            queries=len(cases),
            details=details,
        )