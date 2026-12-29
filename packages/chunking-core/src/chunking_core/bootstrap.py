"""Bootstrap confidence intervals for retrieval metrics.

Every metric the evaluator reports is a mean over queries, so each is bootstrapped
the same way: resample the queries with replacement, recompute the mean, and take
percentiles of the resample distribution. With a small held-out set the interval is
wide, which is the point — it shows which differences are real and which are noise
rather than letting a 20-question sample speak with false precision.

Paired comparisons use the fact that every strategy is scored on the *same* questions:
the per-query differences are paired, and bootstrapping the mean paired difference
tests whether one strategy is credibly better than another on that metric.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

# Per-query detail key -> (display name, format kind).
# These keys are what Evaluator._score stores in each detail dict.
PER_QUERY_METRICS: tuple[tuple[str, str, str], ...] = (
    ("hit", "hit rate", "pct"),
    ("recall", "recall", "pct"),
    ("precision", "precision", "pct"),
    ("rr", "MRR", "dec"),
    ("ndcg", "NDCG", "dec"),
    ("ap", "MAP", "dec"),
    ("rank", "mean rank", "dec"),
    ("retrieved_tokens", "retrieved tokens", "int"),
    ("context_relevance", "ctx relevance", "pct"),
    ("context_redundancy", "ctx redundancy", "pct"),
    ("context_diversity", "ctx diversity", "pct"),
    ("token_efficiency", "token efficiency", "pct"),
    ("duplicate_context_ratio", "dup context", "pct"),
    ("context_completeness", "ctx coverage", "pct"),
)


@dataclass(frozen=True)
class Interval:
    """A bootstrap estimate and its 95% percentile interval.

    Attributes:
        mean: The sample mean (or mean paired difference).
        low: 2.5th percentile of the resample means.
        high: 97.5th percentile of the resample means.
    """

    mean: float
    low: float
    high: float

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero (only meaningful for differences)."""
        return self.low > 0.0 or self.high < 0.0

    def format(self, kind: str) -> str:
        """Format the mean and its interval in one string.

        Args:
            kind: Number format, one of ``pct``, ``dec`` or ``int``.

        Returns:
            For example ``92.9% [88.0%, 96.8%]``.
        """
        return (
            f"{self._format_value(self.mean, kind)} "
            f"[{self._format_value(self.low, kind)}, {self._format_value(self.high, kind)}]"
        )

    @staticmethod
    def _format_value(value: float, kind: str) -> str:
        """Format a single value by kind."""
        if kind == "pct":
            return f"{value:.1%}"
        if kind == "int":
            return f"{value:.0f}"
        return f"{value:.3f}"


class Bootstrap:
    """Resamples per-query metric values to build confidence intervals.

    One instance carries the resampling settings; :meth:`interval` estimates a
    metric and :meth:`paired` estimates the difference between two strategies on
    the same questions.

    Args:
        seed: RNG seed so intervals are reproducible run to run.
        resamples: Number of bootstrap resamples per interval.
    """

    def __init__(self, seed: int = 42, resamples: int = 2000) -> None:
        self.seed = seed
        self.resamples = resamples

    @staticmethod
    def per_query_values(details: list[dict[str, Any]], metric: str) -> list[float]:
        """Pull one metric's per-query values out of the evaluator's details.

        Args:
            details: The ``RetrievalMetrics.details`` list.
            metric: The per-query key, e.g. ``hit`` or ``rr``.

        Returns:
            One float per query.
        """
        return [float(item[metric]) for item in details]

    @staticmethod
    def aligned_values(
        a_details: list[dict[str, Any]], b_details: list[dict[str, Any]], metric: str
    ) -> tuple[list[float], list[float]]:
        """Align two detail sets by question, returning per-query values for both.

        Pairing by question — not position — is what makes the comparison
        paired, since both strategies were scored on the same query set.

        Args:
            a_details: Per-query details for strategy A.
            b_details: Per-query details for strategy B.
            metric: The per-query metric key to align.

        Returns:
            Two equal-length lists, one per strategy, aligned on the shared
            questions. Questions present in only one set are dropped.
        """
        b_map = {item["question"]: float(item[metric]) for item in b_details}
        a_values: list[float] = []
        b_values: list[float] = []
        for item in a_details:
            question = item["question"]
            if question in b_map:
                a_values.append(float(item[metric]))
                b_values.append(b_map[question])
        return a_values, b_values

    def interval(self, values: list[float]) -> Interval:
        """Return the mean and a 95% percentile interval for a per-query metric.

        Args:
            values: One value per query (hit = 0/1, MRR contribution, tokens, ...).

        Returns:
            The sample mean and the 2.5th/97.5th percentiles of the resample means.
        """
        n = len(values)
        if n == 0:
            return Interval(mean=0.0, low=0.0, high=0.0)

        rng = random.Random(self.seed)
        means = [0.0] * self.resamples
        for i in range(self.resamples):
            total = 0.0
            for _ in range(n):
                total += values[rng.randrange(n)]
            means[i] = total / n

        means.sort()
        return Interval(
            mean=sum(values) / n,
            low=self._percentile(means, 0.025),
            high=self._percentile(means, 0.975),
        )

    def paired(self, a: list[float], b: list[float]) -> Interval:
        """Bootstrap the mean paired difference (a - b).

        Args:
            a: Per-query values for strategy A, aligned with ``b`` by query.
            b: Per-query values for strategy B, aligned with ``a`` by query.

        Returns:
            The mean difference and its percentile interval. When
            :attr:`Interval.significant` is true the difference is larger than
            resampling noise.
        """
        n = min(len(a), len(b))
        if n == 0:
            return Interval(mean=0.0, low=0.0, high=0.0)

        diffs = [a[i] - b[i] for i in range(n)]
        rng = random.Random(self.seed)
        means = [0.0] * self.resamples
        for i in range(self.resamples):
            total = 0.0
            for _ in range(n):
                total += diffs[rng.randrange(n)]
            means[i] = total / n

        means.sort()
        return Interval(
            mean=sum(diffs) / n,
            low=self._percentile(means, 0.025),
            high=self._percentile(means, 0.975),
        )

    @staticmethod
    def _percentile(sorted_values: list[float], p: float) -> float:
        """Linear-interpolated percentile of a sorted list."""
        if not sorted_values:
            return 0.0
        k = (len(sorted_values) - 1) * p
        lo = int(k)
        hi = min(len(sorted_values) - 1, lo + 1)
        frac = k - lo
        return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac
