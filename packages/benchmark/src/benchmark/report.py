"""Benchmark reports from a saved run: robustness breakdown and overall comparison.

Report D — robustness: break per-query metrics down by document type, query
category and difficulty, to see where a strategy does particularly poorly.

Report E — overall comparison: one row per strategy combining retrieval quality,
operational cost and latency, plus a Pareto frontier and an optional weighted
composite. The composite is never shown without the underlying metrics, and its
weights are explicit on the command line; there is no hidden default score.

Usage::

    uv run chunking-report                       # latest run, all breakdowns + Pareto
    uv run chunking-report --run <run_id> --k 5
    uv run chunking-report --breakdown category
    uv run chunking-report --weights "mrr=0.5,tokens=0.3,latency=0.2"
"""

from __future__ import annotations

import argparse
from statistics import mean

from chunking_core import ExperimentRun, RunStore

DEFAULT_RUNS_DIR = "runs"

BREAKDOWN_FIELDS: tuple[str, ...] = (
    "kind",
    "category",
    "difficulty",
    "document_length",
    "depth",
)

# Per-query detail key -> display label for the robustness table.
BREAKDOWN_METRICS: tuple[tuple[str, str], ...] = (
    ("hit", "hit"),
    ("rr", "MRR"),
    ("ndcg", "NDCG"),
    ("retrieved_tokens", "tokens"),
)

# Objective directions for the Pareto frontier: (label, key, "max"|"min").
PARETO_OBJECTIVES: tuple[tuple[str, str, str], ...] = (
    ("quality(mrr)", "mrr", "max"),
    ("tokens", "retrieved_tokens", "min"),
    ("p95_latency_ms", "query_latency_p95_ms", "min"),
)


class RobustnessBreakdown:
    """Groups per-query details by a metadata field and averages the metrics."""

    @staticmethod
    def document_length_buckets() -> dict[str, str]:
        """Map corpus kind to a document-length bucket.

        Length is the source document's character count: short (<1000),
        medium (1000-1800), long (>=1800).
        """
        from chunking_core import BenchmarkDataset, Corpus

        lengths = {
            doc.metadata["kind"]: len(doc.page_content)
            for doc in Corpus(BenchmarkDataset.open()).load()
        }
        return {kind: RobustnessBreakdown._length_bucket(size) for kind, size in lengths.items()}

    @staticmethod
    def _length_bucket(size: int) -> str:
        """Bucket a document size into short / medium / long."""
        if size < 1000:
            return "short"
        if size < 1800:
            return "medium"
        return "long"

    @staticmethod
    def summarize_depths(result) -> dict[str, dict[str, float]]:
        """Summarize at every scored retrieval depth, keyed ``k=<depth>``.

        Uses each depth's own per-query details, so the same breakdown that
        runs for kind/category also runs across retrieval depth.
        """
        result_map: dict[str, dict[str, float]] = {}
        for depth, rows in sorted((result.details or {}).items(), key=lambda kv: int(kv[0])):
            if not rows:
                continue
            summary = RobustnessBreakdown.summarize(rows, "kind")
            count = sum(entry["n"] for entry in summary.values())
            entry = {"n": float(count)}
            for key, _label in BREAKDOWN_METRICS:
                # n-weighted mean across the kind buckets, not an unweighted mean of means.
                entry[key] = (
                    sum(e[key] * e["n"] for e in summary.values()) / count if count else 0.0
                )
            result_map[f"k={depth}"] = entry
        return result_map

    @staticmethod
    def summarize(details: list[dict], field: str) -> dict[str, dict[str, float]]:
        """Average :data:`BREAKDOWN_METRICS` within each value of ``field``.

        Args:
            details: Per-query rows from a run (``results[].details[k]``).
            field: ``kind``, ``category``, ``difficulty`` or ``document_length``.

        Returns:
            Mapping of group value to ``{n, hit, rr, ndcg, retrieved_tokens}``.
        """
        if field == "document_length":
            buckets_by_kind = RobustnessBreakdown.document_length_buckets()
            details = [
                {**row, "document_length": buckets_by_kind.get(row.get("kind"), "unknown")}
                for row in details
            ]

        buckets: dict[str, list[dict]] = {}
        for row in details:
            value = row.get(field) or "unknown"
            buckets.setdefault(value, []).append(row)

        result: dict[str, dict[str, float]] = {}
        for value, rows in sorted(buckets.items()):
            entry: dict[str, float] = {"n": float(len(rows))}
            for key, _label in BREAKDOWN_METRICS:
                values = [row[key] for row in rows if key in row]
                entry[key] = mean(values) if values else 0.0
            result[value] = entry
        return result

    @staticmethod
    def format(
        strategy: str, field: str, breakdown: dict[str, dict[str, float]]
    ) -> list[str]:
        """Format a breakdown as printable lines."""
        lines = [f"  {strategy} by {field}:"]
        header = f"    {'value':14} {'n':>3} " + " ".join(
            f"{label:>8}" for _, label in BREAKDOWN_METRICS
        )
        lines.append(header)
        for value, entry in breakdown.items():
            cells = " ".join(
                f"{entry[key]:>8.2f}" if key == "retrieved_tokens" else f"{entry[key]:>8.2f}"
                for key, _ in BREAKDOWN_METRICS
            )
            lines.append(f"    {value:14} {int(entry['n']):>3} {cells}")
        return lines


class ParetoFrontier:
    """Non-dominated strategies across quality, tokens and latency."""

    @staticmethod
    def points(run: ExperimentRun, k: int) -> dict[str, dict[str, float]]:
        """Build the objective values for every strategy at depth ``k``.

        Quality is the MRR at ``k``; tokens is the mean retrieved tokens; latency
        is the p95 query latency. A strategy missing any objective is skipped.
        """
        result: dict[str, dict[str, float]] = {}
        for strategy in run.results:
            metrics = strategy.metrics.get(k)
            if metrics is None:
                metrics = strategy.metrics.get(str(k))
            if metrics is None:
                continue
            point = {
                "mrr": float(metrics.get("mrr", 0.0)),
                "retrieved_tokens": float(metrics.get("retrieved_tokens", 0.0)),
                "query_latency_p95_ms": float(
                    strategy.operational.get("query_latency_p95_ms", 0.0)
                ),
            }
            result[strategy.strategy] = point
        return result

    @staticmethod
    def dominates(a: dict[str, float], b: dict[str, float]) -> bool:
        """True when ``a`` is at least as good on every objective and strictly better on one."""
        better_or_equal = True
        strictly_better = False
        for _label, key, direction in PARETO_OBJECTIVES:
            if direction == "max":
                if a[key] < b[key]:
                    better_or_equal = False
                if a[key] > b[key]:
                    strictly_better = True
            else:
                if a[key] > b[key]:
                    better_or_equal = False
                if a[key] < b[key]:
                    strictly_better = True
        return better_or_equal and strictly_better

    @classmethod
    def frontier(cls, points: dict[str, dict[str, float]]) -> list[str]:
        """Return the non-dominated strategy names."""
        names = list(points)
        result = []
        for name in names:
            dominated = any(
                cls.dominates(points[other], points[name]) for other in names if other != name
            )
            if not dominated:
                result.append(name)
        return result


class CompositeScore:
    """Optional weighted score over quality, tokens and latency.

    Each dimension is min-max normalised across the strategies in the run so
    better is 1.0. The weights are explicit and must sum to 1; the underlying
    normalised values are always printed alongside the composite.

    Args:
        weights: Mapping of ``mrr`` / ``tokens`` / ``latency`` to weights.
    """

    DIMENSIONS: tuple[str, ...] = ("mrr", "tokens", "latency")

    def __init__(self, weights: dict[str, float]) -> None:
        if set(weights) - set(self.DIMENSIONS):
            raise ValueError(f"unknown weight dimension(s): {set(weights) - set(self.DIMENSIONS)}")
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1.0, got {total}")
        self.weights = dict(weights)

    @staticmethod
    def _normalise(values: dict[str, float], *, higher_is_better: bool) -> dict[str, float]:
        if not values:
            return {}
        low, high = min(values.values()), max(values.values())
        if high == low:
            return {key: 1.0 for key in values}
        if higher_is_better:
            return {key: (value - low) / (high - low) for key, value in values.items()}
        return {key: (high - value) / (high - low) for key, value in values.items()}

    def score(self, points: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        """Return per-strategy normalised values and weighted composite.

        Args:
            points: Output of :meth:`ParetoFrontier.points`.

        Returns:
            Mapping of strategy to ``{normalised dimensions..., "composite"}``.
        """
        columns = {
            "mrr": self._normalise({k: p["mrr"] for k, p in points.items()}, higher_is_better=True),
            "tokens": self._normalise(
                {k: p["retrieved_tokens"] for k, p in points.items()}, higher_is_better=False
            ),
            "latency": self._normalise(
                {k: p["query_latency_p95_ms"] for k, p in points.items()}, higher_is_better=False
            ),
        }
        result: dict[str, dict[str, float]] = {}
        for strategy in points:
            row = {dim: columns[dim][strategy] for dim in columns}
            row["composite"] = sum(self.weights.get(dim, 0.0) * row[dim] for dim in self.DIMENSIONS)
            result[strategy] = row
        return result


class ReportBuilder:
    """Prints Report D (robustness) and Report E (overall comparison) for one run."""

    def __init__(self, run: ExperimentRun, k: int | None = None) -> None:
        self.run = run
        self.k = k if k is not None else self._default_k()

    def _default_k(self) -> int:
        """Pick the first retrieval depth available in the run."""
        for result in self.run.results:
            if result.metrics:
                return int(next(iter(sorted(result.metrics))))
        return 5

    def _details(self, result) -> list[dict]:
        return result.details.get(self.k) or result.details.get(str(self.k)) or []

    def print_scope(self) -> None:
        """Print the run's dataset and profile scope (what its results may claim)."""
        dataset = self.run.dataset
        profile = self.run.config.profile or "demo"
        name = getattr(dataset, "name", "") or dataset.path
        purpose = getattr(dataset, "purpose", "") or "unspecified"
        print(
            f"scope: dataset {name} v{dataset.version} ({dataset.queries} queries)  "
            f"profile={profile}  purpose={purpose}"
        )
        print("  Claims: see the profile's stated purpose; demo results are illustrative.\n")

    def print_robustness(self, fields: tuple[str, ...] = BREAKDOWN_FIELDS) -> None:
        """Print Report D: metric breakdown by the given metadata fields."""
        self.print_scope()
        print(f"Report D — robustness breakdown (run {self.run.run_id}, k={self.k}):\n")
        for result in self.run.results:
            details = self._details(result)
            if not details:
                continue
            for field in fields:
                if field == "depth":
                    breakdown = RobustnessBreakdown.summarize_depths(result)
                else:
                    breakdown = RobustnessBreakdown.summarize(details, field)
                for line in RobustnessBreakdown.format(result.strategy, field, breakdown):
                    print(line)
                print()

    def print_overall(self) -> None:
        """Print Report E: overall comparison, Pareto frontier and composite."""
        points = ParetoFrontier.points(self.run, self.k)
        print(f"Report E — overall comparison (run {self.run.run_id}, k={self.k}):\n")
        header = (
            f"  {'strategy':22} {'mrr':>6} {'coverage':>8} {'tokens':>7} {'p95_ms':>8} "
            f"{'index_s':>8} {'chunks':>7}"
        )
        print(header)
        for result in self.run.results:
            point = points.get(result.strategy)
            if point is None:
                continue
            metrics = result.metrics.get(self.k) or result.metrics.get(str(self.k)) or {}
            coverage = float(metrics.get("context_completeness", 0.0))
            print(
                f"  {result.strategy:22} {point['mrr']:>6.3f} {coverage:>8.1%} "
                f"{point['retrieved_tokens']:>7.0f} {point['query_latency_p95_ms']:>8.1f} "
                f"{result.operational.get('index_seconds', 0.0):>8.2f} "
                f"{int(result.operational.get('chunks', 0)):>7}"
            )
        if points:
            frontier = ParetoFrontier.frontier(points)
            print(f"\n  Pareto-optimal (quality vs tokens vs latency): {', '.join(frontier)}")
            print("  Objectives: mrr (max), retrieved tokens (min), p95 query latency (min).")

    def print_composite(self, weights: dict[str, float]) -> None:
        """Print the weighted composite with the normalised dimensions behind it."""
        points = ParetoFrontier.points(self.run, self.k)
        scores = CompositeScore(weights).score(points)
        print("\n  Weighted composite (normalised 0-1, higher is better):")
        print(f"  weights: {weights}")
        print(f"  {'strategy':22} {'mrr_n':>7} {'tok_n':>7} {'lat_n':>7} {'composite':>10}")
        for strategy, row in sorted(scores.items(), key=lambda kv: -kv[1]["composite"]):
            print(
                f"  {strategy:22} {row['mrr']:>7.3f} {row['tokens']:>7.3f} "
                f"{row['latency']:>7.3f} {row['composite']:>10.3f}"
            )


    def print_cost(self, price_per_mtok: float = 0.0) -> None:
        """Print the estimated token cost at a configurable price per 1M tokens.

        Cost = (index tokens + retrieved tokens across all queries) / 1e6 *
        price. The default price is 0 (a local Ollama model has no per-token
        charge); pass a price to compare against a hosted embedding model.
        """
        print("\n  Cost estimate (tokens x price per 1M tokens):")
        print(f"  price: ${price_per_mtok:.2f} per 1M tokens")
        print(
            f"  {'strategy':22} {'index_tok':>10} {'retrieve_tok':>13} "
            f"{'total_tok':>11} {'cost':>9}"
        )
        for result in self.run.results:
            metrics = result.metrics.get(self.k) or result.metrics.get(str(self.k)) or {}
            queries = int(metrics.get("queries", 0))
            index_tokens = float(result.operational.get("tokens_total", 0))
            retrieve_tokens = float(metrics.get("retrieved_tokens", 0.0)) * queries
            total = index_tokens + retrieve_tokens
            cost = total / 1_000_000 * price_per_mtok
            print(
                f"  {result.strategy:22} {index_tokens:>10.0f} {retrieve_tokens:>13.0f} "
                f"{total:>11.0f} {cost:>9.4f}"
            )


class ReportCli:
    """Parses the report command line and prints the requested reports."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Robustness breakdown (Report D) and overall comparison (Report E) from a saved run.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
        self._parser.add_argument("--run", default=None, help="run id (default: latest)")
        self._parser.add_argument("--k", type=int, default=None, help="retrieval depth to report")
        self._parser.add_argument(
            "--breakdown",
            choices=["all", "kind", "category", "difficulty", "document_length", "depth"],
            default="all",
            help="Report D grouping field",
        )
        self._parser.add_argument(
            "--price-per-mtok",
            type=float,
            default=0.0,
            help="price per 1M tokens for the cost estimate (0 = local, no charge)",
        )
        self._parser.add_argument(
            "--weights",
            default=None,
            help='optional composite weights, e.g. "mrr=0.5,tokens=0.3,latency=0.2"',
        )

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    @staticmethod
    def parse_weights(spec: str) -> dict[str, float]:
        """Parse ``"mrr=0.5,tokens=0.3,latency=0.2"`` into a weight dict."""
        weights: dict[str, float] = {}
        for part in spec.split(","):
            name, _, value = part.partition("=")
            if not name or not value:
                raise ValueError(f"malformed weight entry: {part!r}")
            weights[name.strip()] = float(value)
        return weights

    def run(self) -> None:
        args = self._parser.parse_args()
        store = RunStore(args.runs_dir)
        run = store.load(args.run) if args.run else (store.latest(1) or [None])[0]
        if run is None:
            raise SystemExit(f"no runs in {args.runs_dir}")

        builder = ReportBuilder(run, k=args.k)
        fields = BREAKDOWN_FIELDS if args.breakdown == "all" else (args.breakdown,)
        builder.print_robustness(fields)
        builder.print_overall()
        builder.print_cost(args.price_per_mtok)
        if args.weights:
            builder.print_composite(self.parse_weights(args.weights))


if __name__ == "__main__":
    ReportCli.main()
