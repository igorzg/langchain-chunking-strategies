"""Common retrieval benchmark.

The per-strategy examples intentionally score each strategy on the document
kinds it loads, which is fair for a format question but not for ranking one
strategy above another. This benchmark closes that gap: it runs the strategies
whose output is directly comparable — fixed character, recursive, token-based
and semantic — against an **identical** set of documents, questions, retrieval
depth and embedding model, so the headline numbers are apples-to-apples.

Excluded by design:

- *structure-aware* and *structured* only handle specific formats, so they
  cannot be scored on the shared prose corpus on equal footing.
- *parent document* returns parent chunks that are far larger than the chunks
  the other strategies return, so it is compared on a token budget elsewhere,
  not here.
- *late chunking* has no vector-store retrieval path yet.

By default the benchmark scores the held-out ``test`` split, so the numbers are
not the ones used to pick chunk sizes in the sweep.
"""

from __future__ import annotations

import argparse
import importlib

from chunking_core import Settings

# (module, class, display name)
STRATEGIES = [
    ("strategy_01_fixed.strategy", "FixedCharacterStrategy", "01 Fixed character"),
    ("strategy_02_recursive.strategy", "RecursiveStrategy", "02 Recursive (default)"),
    ("strategy_04_token_based.strategy", "TokenBasedStrategy", "04 Token-based"),
    ("strategy_06_semantic.strategy", "SemanticStrategy", "06 Semantic"),
]

DEFAULT_KINDS = ["markdown", "prose", "longform"]


class BenchmarkRunner:
    """Runs the comparable strategies on one shared evaluation set."""

    def __init__(self, *, kinds: list[str], split: str | None, k: int) -> None:
        self.kinds = kinds
        self.split = split
        self.k = k

    def run(self) -> None:
        print(
            f"common benchmark: kinds={self.kinds}  split={self.split or 'all'}  k={self.k}\n"
        )
        rows: list[tuple[str, int, object]] = []
        for module, class_name, display in STRATEGIES:
            cls = getattr(importlib.import_module(module), class_name)
            strategy = cls(
                Settings(mode="index", kinds=self.kinds, split=self.split, k=self.k, reset=True)
            )
            chunks = strategy.chunk()
            pipeline = strategy.build_pipeline()
            pipeline.index(chunks)
            metrics = pipeline.score(kinds=self.kinds, split=self.split, k=self.k)
            pipeline.store.drop()
            if metrics is None:
                continue
            rows.append((display, len(chunks), metrics))

        self._print(rows)

    def _print(self, rows: list[tuple[str, int, object]]) -> None:
        header = (
            f"{'strategy':22} {'chunks':>6} {'q':>3} {'hit':>7} {'MRR':>6} "
            f"{'NDCG':>6} {'ctxP':>6} {'psgR':>6} {'tokens':>7}"
        )
        print(header)
        for display, count, metrics in rows:
            print(
                f"{display:22} {count:>6} {metrics.queries:>3} {metrics.hit_rate:>7.1%} "
                f"{metrics.mrr:>6.3f} {metrics.ndcg:>6.3f} "
                f"{metrics.context_precision:>6.1%} {metrics.passage_recall:>6.1%} "
                f"{metrics.retrieved_tokens:>7.0f}"
            )
        print()
        print("All rows share the same documents, questions, split, k and embedding model.")
        print("Parent-document, structure-aware, structured and late chunking are excluded")
        print("because their document scope or returned unit differs.")


class BenchmarkCli:
    """Parses the benchmark command line and runs a ``BenchmarkRunner``."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Compare strategies on an identical evaluation set.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("--kinds", nargs="*", default=DEFAULT_KINDS)
        self._parser.add_argument(
            "--split", choices=["dev", "test"], default="test", help="held-out split to score"
        )
        self._parser.add_argument("--k", type=int, default=5)

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        BenchmarkRunner(kinds=args.kinds, split=args.split, k=args.k).run()