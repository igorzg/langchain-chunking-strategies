"""Human annotation and judge validation.

The dataset's relevance grades are seeded and the LLM judge is unvalidated —
both need a human. This module provides the *mechanism*: a store for human
labels, an applier that writes human grades into the dataset, and an agreement
report that compares LLM verdicts with human ones. It does not invent labels;
until a human fills them, the dataset provenance stays "seeded".

Labels file shape (JSON)::

    {
      "grades":  {"<query_id>": {"<passage_id>": 3, ...}, ...},
      "verdicts": {"<query_id>": {"faithfulness": 5, "completeness": 4, "relevance": 5}, ...}
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VERDICT_DIMENSIONS: tuple[str, ...] = ("faithfulness", "completeness", "relevance")


@dataclass(frozen=True)
class Agreement:
    """Agreement between human and LLM judge scores on one dimension.

    Attributes:
        dimension: ``faithfulness``, ``completeness`` or ``relevance``.
        n: Number of queries with both a human and an LLM score.
        mae: Mean absolute error (human - LLM), in score points.
        exact: Share of queries whose scores match exactly.
        pearson: Pearson correlation, or ``None`` when either side has no variance.
    """

    dimension: str
    n: int
    mae: float
    exact: float
    pearson: float | None


class AnnotationStore:
    """Stores relevance grades and judge verdicts in one JSON file.

    The file may carry a ``source`` field: ``"human"`` (default) for labels a
    person entered, or ``"model-drafted"`` for a draft produced by
    :class:`LabelDrafts`. A draft is never a substitute for human labels; the
    validator warns when it is asked to compare against one.

    Args:
        path: JSON file. Missing file starts an empty store.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._grades: dict[str, dict[str, int]] = {}
        self._verdicts: dict[str, dict[str, int]] = {}
        self._source = "human"
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._grades = data.get("grades", {})
            self._verdicts = data.get("verdicts", {})
            self._source = data.get("source", "human")

    @property
    def source(self) -> str:
        """Who produced the labels: ``human`` or ``model-drafted``."""
        return self._source

    def set_grade(self, query_id: str, passage_id: str, grade: int) -> None:
        """Record a human relevance grade (0–3) for one passage of one query."""
        if not 0 <= int(grade) <= 3:
            raise ValueError(f"grade must be 0-3, got {grade}")
        self._grades.setdefault(query_id, {})[passage_id] = int(grade)

    def set_verdict(self, query_id: str, dimension: str, score: int) -> None:
        """Record a human judge score (0–5) for one dimension of one query."""
        if dimension not in VERDICT_DIMENSIONS:
            raise ValueError(f"unknown verdict dimension: {dimension!r}")
        if not 0 <= int(score) <= 5:
            raise ValueError(f"score must be 0-5, got {score}")
        self._verdicts.setdefault(query_id, {})[dimension] = int(score)

    @property
    def grades(self) -> dict[str, dict[str, int]]:
        """All recorded grades: query_id -> passage_id -> grade."""
        return {key: dict(value) for key, value in self._grades.items()}

    @property
    def verdicts(self) -> dict[str, dict[str, int]]:
        """All recorded verdicts: query_id -> dimension -> score."""
        return {key: dict(value) for key, value in self._verdicts.items()}

    def save(self) -> None:
        """Write the store back to its JSON file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {"source": self._source, "grades": self._grades, "verdicts": self._verdicts},
                indent=2,
            ),
            encoding="utf-8",
        )


class RelevanceApplier:
    """Writes human grades into a copy of the evaluation dataset."""

    @staticmethod
    def apply(dataset_path: str | Path, store: AnnotationStore) -> tuple[dict[str, Any], dict[str, int]]:
        """Return the dataset with human grades applied and a count of changes.

        Grades are only replaced where the store has a human label; untouched
        passages keep their seeded grade. The provenance note is updated to
        say how many passages were human-graded.

        Args:
            dataset_path: Path to the evaluation dataset JSON.
            store: Human grades.

        Returns:
            ``(dataset, counts)`` where counts has ``total``, ``graded`` (number
            of passages graded by a human) and ``queries`` (queries touched).
        """
        dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        grades = store.grades
        total = graded = 0
        queries_touched = 0

        for query in dataset.get("queries", []):
            query_grades = grades.get(query.get("query_id", ""), {})
            touched = False
            for passage in query.get("relevant_passages", []):
                total += 1
                passage_id = passage.get("id", "")
                if passage_id in query_grades:
                    passage["grade"] = int(query_grades[passage_id])
                    graded += 1
                    touched = True
            if touched:
                queries_touched += 1

        if graded:
            dataset["provenance"] = (
                f"Partially human-annotated: {graded} of {total} passages have a "
                "human relevance grade; the rest remain seeded."
            )
        return dataset, {"total": total, "graded": graded, "queries": queries_touched}


class JudgeAgreement:
    """Compares LLM judge verdicts with human verdicts."""

    @staticmethod
    def _pearson(xs: list[float], ys: list[float]) -> float | None:
        """Pearson correlation, or None when either side has zero variance."""
        if len(xs) < 2:
            return None
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
        den_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
        if den_x == 0 or den_y == 0:
            return None
        return num / (den_x * den_y)

    @classmethod
    def compare(
        cls,
        llm_verdicts: dict[str, dict[str, int]],
        human_verdicts: dict[str, dict[str, int]],
    ) -> list[Agreement]:
        """Compute agreement per dimension over the queries both sides scored.

        Args:
            llm_verdicts: query_id -> dimension -> 0-5 score from the LLM judge.
            human_verdicts: query_id -> dimension -> 0-5 score from a human.

        Returns:
            One :class:`Agreement` per :data:`VERDICT_DIMENSIONS` entry.
        """
        results: list[Agreement] = []
        for dimension in VERDICT_DIMENSIONS:
            pairs = [
                (llm_verdicts[qid][dimension], human_verdicts[qid][dimension])
                for qid in unique_queries(llm_verdicts) & unique_queries(human_verdicts)
                if dimension in llm_verdicts[qid] and dimension in human_verdicts[qid]
            ]
            n = len(pairs)
            if n == 0:
                results.append(Agreement(dimension=dimension, n=0, mae=0.0, exact=0.0, pearson=None))
                continue
            llm_scores = [float(a) for a, _ in pairs]
            human_scores = [float(b) for _, b in pairs]
            mae = sum(abs(a - b) for a, b in zip(llm_scores, human_scores)) / n
            exact = sum(1 for a, b in pairs if a == b) / n
            results.append(
                Agreement(
                    dimension=dimension,
                    n=n,
                    mae=mae,
                    exact=exact,
                    pearson=cls._pearson(llm_scores, human_scores),
                )
            )
        return results


def unique_queries(verdicts: dict[str, dict[str, int]]) -> set[str]:
    """Query ids present in a verdict mapping."""
    return set(verdicts)


def llm_verdicts_from_report(report_path: str | Path) -> dict[str, dict[str, int]]:
    """Read per-query LLM verdicts from a ``chunking-rag-eval`` JSON report.

    Takes the first strategy's provenanced details: ``query_id`` ->
    ``faithfulness`` / ``completeness`` / ``relevance`` (0-5). Entries whose
    verdict failed to parse (an ``error``) are skipped.

    Args:
        report_path: Path to a report written with ``--judge llm --json``.

    Returns:
        query_id -> dimension -> score.
    """
    data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    details = data.get("details", {})
    if isinstance(details, dict) and details:
        rows = next(iter(details.values()))
    else:
        rows = details if isinstance(details, list) else []
    verdicts: dict[str, dict[str, int]] = {}
    for row in rows:
        if "error" in row:
            continue
        qid = row.get("query_id", "")
        if not qid:
            continue
        verdicts[qid] = {
            dimension: int(row[dimension])
            for dimension in VERDICT_DIMENSIONS
            if dimension in row
        }
    return verdicts


class LabelDrafts:
    """Builds a *model-drafted* labels file for a human to review.

    This is not human annotation. The draft copies the dataset's seeded grades
    into ``grades`` and the LLM judge's own scores into ``verdicts``, so
    "comparing" the judge against the draft would be circular — it only exists
    to give a reviewer a starting point. The payload is marked
    ``source: model-drafted`` and the validator warns when it sees that.
    """

    @staticmethod
    def build(
        dataset_path: str | Path,
        report_path: str | Path | None = None,
        *,
        created_at: str = "",
    ) -> dict[str, Any]:
        """Build the draft payload.

        Args:
            dataset_path: Evaluation dataset; seeded grades become draft grades.
            report_path: Optional ``chunking-rag-eval --judge llm --json`` report;
                its verdicts become draft verdicts.
            created_at: Optional timestamp string for provenance.

        Returns:
            A dict with ``source``, ``note``, ``grades`` and ``verdicts``.
        """
        dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        grades: dict[str, dict[str, int]] = {}
        for query in dataset.get("queries", []):
            query_grades = {
                passage["id"]: int(passage.get("grade", 0))
                for passage in query.get("relevant_passages", [])
                if "id" in passage
            }
            if query_grades:
                grades[query.get("query_id", "")] = query_grades

        verdicts = (
            llm_verdicts_from_report(report_path) if report_path else {}
        )
        return {
            "source": "model-drafted",
            "note": (
                "NOT human labels. Grades are the dataset's seeded grades and verdicts "
                "are the LLM judge's own scores. Review each entry, correct it, and "
                "copy the confirmed rows into datasets/demo/annotations/human_labels.json."
            ),
            "created_at": created_at or _utc_now(),
            "grades": grades,
            "verdicts": verdicts,
        }

    @staticmethod
    def write(
        out_path: str | Path,
        dataset_path: str | Path,
        report_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Write the draft payload to ``out_path`` and return it."""
        payload = LabelDrafts.build(dataset_path, report_path)
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


def _utc_now() -> str:
    """Current UTC time as an ISO-8601 string."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
