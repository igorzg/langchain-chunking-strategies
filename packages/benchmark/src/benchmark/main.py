"""Common retrieval benchmark — all eight strategies.

Every strategy is scored on an **identical** set of documents, questions,
retrieval depth and (for the Qdrant-backed ones) embedding model. The common
corpus is ``markdown`` and ``html`` because those are the only kinds every
strategy can process: the format-specific splitters (structured, structure-aware)
require Markdown/HTML, while the generic ones handle anything.

Three rows carry caveats, printed next to their names:

- *parent document* returns parent chunks rather than children. Several matched
  children collapse onto one parent, so its retrieved-token total can be
  *lower* than the chunk strategies even though each unit is larger — the token
  column reports the actual budget.
- *late chunking* retrieves in-memory over precomputed late vectors and uses a
  local transformer (all-MiniLM-L6-v2) rather than Ollama's nomic-embed-text,
  because Ollama cannot supply token embeddings.
- *structured* and *structure-aware* are format-specific but fully comparable
  on this Markdown+HTML corpus.

Every metric is reported with a 95% bootstrap confidence interval, and each
strategy is compared pairwise against the recommended default (recursive), so a
difference is only treated as real when its paired interval excludes zero.
"""

from __future__ import annotations

import argparse
import importlib

from chunking_core import Evaluator, Settings
from chunking_core.bootstrap import PER_QUERY_METRICS, Bootstrap

# (module, class, display name)
STRATEGIES = [
    ("strategy_01_fixed.strategy", "FixedCharacterStrategy", "01 Fixed character"),
    ("strategy_02_recursive.strategy", "RecursiveStrategy", "02 Recursive (default)"),
    ("strategy_03_structured.strategy", "StructuredStrategy", "03 Structured"),
    ("strategy_04_token_based.strategy", "TokenBasedStrategy", "04 Token-based"),
    ("strategy_05_structure_aware.strategy", "StructureAwareStrategy", "05 Structure-aware"),
    ("strategy_06_semantic.strategy", "SemanticStrategy", "06 Semantic"),
    ("strategy_07_parent_document.strategy", "ParentDocumentStrategy", "07 Parent document"),
    ("strategy_08_late_chunking.strategy", "LateChunkingStrategy", "08 Late chunking"),
]

# Every strategy can split these; see the module docstring.
DEFAULT_KINDS = ["markdown", "html"]

# Metrics compared pairwise against the baseline; the rest are per-strategy only.
PAIRWISE_KEYS = ("hit", "rr", "retrieved_tokens")


class BenchmarkRunner:
    """Runs all eight strategies on one shared evaluation set."""

    def __init__(
        self, *, kinds: list[str], split: str | None, k: int, seed: int, resamples: int
    ) -> None:
        self.kinds = kinds
        self.split = split
        self.k = k
        self.seed = seed
        self.resamples = resamples

    def run(self) -> None:
        evaluator = Evaluator()
        cases = evaluator.load(kinds=self.kinds, split=self.split)
        bootstrap = Bootstrap(seed=self.seed, resamples=self.resamples)
        print(
            f"common benchmark: kinds={self.kinds}  split={self.split or 'all'}  "
            f"k={self.k}  n={len(cases)}  resamples={self.resamples}  seed={self.seed}\n"
        )

        rows: list[tuple[str, list[dict], str]] = []
        for module, class_name, display in STRATEGIES:
            cls = getattr(importlib.import_module(module), class_name)
            strategy = cls(
                Settings(mode="index", kinds=self.kinds, split=self.split, k=self.k, reset=True)
            )
            retriever, note = strategy.benchmark_retriever(self.k)
            metrics = evaluator.score(retriever, cases, k=self.k)
            strategy.cleanup_benchmark()
            rows.append((display, metrics.details, note))

        self._print_table(rows, bootstrap)
        self._print_pairs(rows, bootstrap)

    def _print_table(self, rows: list[tuple[str, list[dict], str]], bootstrap: Bootstrap) -> None:
        print("Per-strategy metrics with 95% bootstrap confidence intervals:\n")
        for display, details, note in rows:
            suffix = f"  [{note}]" if note else ""
            print(f"  {display}{suffix}  (n={len(details)})")
            for key, label, kind in PER_QUERY_METRICS:
                interval = bootstrap.interval(Bootstrap.per_query_values(details, key))
                print(f"    {label:<17}: {interval.format(kind)}")
            print()

    def _print_pairs(self, rows: list[tuple[str, list[dict], str]], bootstrap: Bootstrap) -> None:
        baseline_index = next(
            (i for i, (_, _, _) in enumerate(rows) if "recursive" in rows[i][0].lower()), 0
        )
        baseline_display, baseline_details, _ = rows[baseline_index]
        print(
            f"Pairwise vs baseline '{baseline_display}' "
            "(95% CI of the mean paired difference; * = excludes 0):\n"
        )
        for i, (display, details, _) in enumerate(rows):
            if i == baseline_index:
                continue
            print(f"  {display}  vs  {baseline_display}")
            for key, label, kind in PER_QUERY_METRICS:
                if key not in PAIRWISE_KEYS:
                    continue
                a, b = Bootstrap.aligned_values(details, baseline_details, key)
                interval = bootstrap.paired(a, b)
                marker = " *" if interval.significant else ""
                print(
                    f"    {label:<17}: {interval.mean:+.3f} "
                    f"[{interval.low:+.3f}, {interval.high:+.3f}]{marker}"
                )
            print()

        n = len(rows[0][1]) if rows else 0
        print(
            f"n={n} questions. With a sample this small the intervals are wide by design; "
            "treat a non-significant difference as 'cannot tell', not 'equal'."
        )
        print("All rows share the same documents, questions, split and k.")
        print(
            "Parent-document returns larger parents and late chunking uses an in-memory "
            "index with a different embedding model — see the notes next to each row."
        )


class BenchmarkCli:
    """Parses the benchmark command line and runs a ``BenchmarkRunner``."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Compare all strategies on an identical evaluation set, with confidence intervals.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument(
            "--kinds",
            nargs="*",
            default=DEFAULT_KINDS,
            help="common corpus kinds every strategy can split",
        )
        self._parser.add_argument(
            "--split",
            choices=["dev", "test", "all"],
            default="test",
            help="evaluation split to score; 'all' scores both",
        )
        self._parser.add_argument("--k", type=int, default=5)
        self._parser.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples")
        self._parser.add_argument("--seed", type=int, default=42, help="bootstrap RNG seed")

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        split = None if args.split == "all" else args.split
        BenchmarkRunner(
            kinds=args.kinds,
            split=split,
            k=args.k,
            seed=args.seed,
            resamples=args.resamples,
        ).run()
