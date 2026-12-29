"""Tune by measuring: sweep chunk size and overlap, report hit rate and MRR.

This implements the guide's measurement loop. Rather than arguing about which
chunk size is right, it indexes the corpus once per configuration, scores each
against the evaluation cases, and prints a ranked summary so the simplest
winning setup can be kept.

Run it with::

    uv run chunking-sweep
    uv run chunking-sweep --sizes 300 500 --overlaps 0 0.2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .corpus import Corpus
from .providers import ProviderRegistry
from .evaluate import Evaluator
from .strategy import ChunkingStrategy
from .vectorstore import QdrantStore


@dataclass(frozen=True)
class SweepResult:
    """One configuration's scores.

    Attributes:
        size: Chunk size used, in characters.
        overlap_fraction: Overlap as a fraction of ``size``, not an absolute
            value.
        chunks: How many chunks the configuration produced.
        hit_rate: Share of queries whose answer appeared in the top ``k``.
        mrr: Mean reciprocal rank of the first correct chunk.
    """

    size: int
    overlap_fraction: float
    chunks: int
    hit_rate: float
    mrr: float


class TuningSweep:
    """Runs the guide's loop: vary size and overlap, score each, keep the winner.

    Each configuration gets its own throwaway collection, which is dropped as
    soon as it has been scored so the sweep does not litter Qdrant.
    """

    def __init__(
        self,
        *,
        corpus: Corpus,
        evaluator: Evaluator,
        sizes: list[int],
        overlaps: list[float],
        kinds: list[str] | None = None,
        split: str | None = "dev",
        k: int = 5,
    ) -> None:
        """Initialise the sweep.

        Args:
            corpus: Corpus to split and index.
            evaluator: Scores each configuration's retriever.
            sizes: Chunk sizes to try, in characters.
            overlaps: Overlap fractions of chunk size to try, for example
                ``0.0``, ``0.1``, ``0.2``.
            kinds: Restrict to these corpus kinds, and to evaluation cases of
                the same kinds. ``None`` means all.
            split: Which evaluation split to tune on. Defaults to ``dev`` so
                the final numbers are reported on a held-out ``test`` split
                rather than the data used to pick the parameters.
            k: How many chunks to retrieve per query.
        """
        self.corpus = corpus
        self.evaluator = evaluator
        self.sizes = sizes
        self.overlaps = overlaps
        self.kinds = kinds
        self.split = split
        self.k = k
        self._embeddings = ProviderRegistry.create_embedding()

    def run(self) -> list[SweepResult]:
        """Run every size/overlap combination and score it.

        Returns:
            One ``SweepResult`` per configuration, in the order run.
            Progress is printed as each finishes.
        """
        documents = self.corpus.load(kinds=self.kinds)
        cases = self.evaluator.load(kinds=self.kinds, split=self.split)
        print(
            f"corpus documents: {len(documents)}   queries: {len(cases)}   "
            f"split: {self.split or 'all'}   k: {self.k}\n"
        )

        results: list[SweepResult] = []
        for size in self.sizes:
            for fraction in self.overlaps:
                overlap = int(size * fraction)
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=size,
                    chunk_overlap=overlap,
                    separators=ChunkingStrategy.SEPARATORS,
                    keep_separator="end",
                )
                chunks = splitter.split_documents(documents)
                collection = QdrantStore.collection_name(f"sweep-{size}-{int(fraction * 100)}")
                store = QdrantStore(self._embeddings.embeddings(), collection, reset=True)
                store.add(chunks)

                metrics = self.evaluator.score(store.retriever(self.k), cases, k=self.k)
                results.append(
                    SweepResult(
                        size=size,
                        overlap_fraction=fraction,
                        chunks=len(chunks),
                        hit_rate=metrics.hit_rate,
                        mrr=metrics.mrr,
                    )
                )
                store.drop()
                print(
                    f"  size={size:<5} overlap={fraction:<4.0%} chunks={len(chunks):<4} "
                    f"hit_rate={metrics.hit_rate:.1%}  mrr={metrics.mrr:.3f}"
                )
        return results

    def report(self, results: list[SweepResult]) -> None:
        """Print a ranked summary table.

        Args:
            results: Configurations to summarise, ordered by hit rate then MRR,
                best first.
        """
        print("\n== summary ==")
        print(f"{'size':>6} {'overlap':>8} {'chunks':>7} {'hit rate':>9} {'MRR':>7}")
        for row in sorted(results, key=lambda r: (-r.hit_rate, -r.mrr)):
            print(
                f"{row.size:>6} {row.overlap_fraction:>7.0%} {row.chunks:>7} "
                f"{row.hit_rate:>9.1%} {row.mrr:>7.3f}"
            )


class SweepCli:
    """Parses the sweep command line and runs a ``TuningSweep``.

    Backs the ``chunking-sweep`` console script.
    """

    def __init__(self) -> None:
        """Build the argument parser with the guide's default grid."""
        self._parser = argparse.ArgumentParser(
            description="Sweep recursive-splitter settings and score each one.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("--sizes", nargs="*", type=int, default=[300, 500, 800, 1000])
        self._parser.add_argument(
            "--overlaps", nargs="*", type=float, default=[0.0, 0.1, 0.2], help="fraction of chunk size"
        )
        self._parser.add_argument("--kinds", nargs="*", default=None)
        self._parser.add_argument(
            "--split", choices=["dev", "test"], default="dev", help="evaluation split to tune on"
        )
        self._parser.add_argument(
            "--dataset",
            default=None,
            help="benchmark dataset name or path (default CHUNKING_DATASET or demo)",
        )
        self._parser.add_argument("--k", type=int, default=5)

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        """Parse arguments, run the sweep and print the summary."""
        from .dataset import BenchmarkDataset

        args = self._parser.parse_args()
        dataset = BenchmarkDataset.open(args.dataset)
        sweep = TuningSweep(
            corpus=Corpus(dataset),
            evaluator=Evaluator(dataset=dataset),
            sizes=args.sizes,
            overlaps=args.overlaps,
            kinds=args.kinds,
            split=args.split,
            k=args.k,
        )
        sweep.report(sweep.run())