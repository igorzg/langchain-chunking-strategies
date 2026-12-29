"""Measure embedding throughput against Ollama at several worker counts.

The embedding benchmark computes the same vectors for the same texts in
sequential and in parallel batches and prints wall time, chunks/s and
vectors/s. Concurrent embedding only makes sense when the embedding server
tolerates the load; the measurement is what tells you.

Usage::

    uv run chunking-throughput                    # workers 1, 2, 4
    uv run chunking-throughput --workers 1 2 4 8
"""

from __future__ import annotations

import argparse
import time

from chunking_core import BenchmarkDataset, Corpus, ParallelEmbedder, ProviderRegistry
from chunking_core.strategy import ChunkingStrategy
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_WORKERS: tuple[int, ...] = (1, 2, 4)


class ThroughputRunner:
    """Measures embedding time for one worker count at a time."""

    def __init__(
        self,
        *,
        kinds: list[str] | None = None,
        chunk_size: int = 800,
        overlap: int = 120,
        batch_size: int = 16,
        embedding_factory=None,
    ) -> None:
        self.kinds = kinds
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.batch_size = batch_size
        self._embedding_factory = embedding_factory or (
            lambda: ProviderRegistry.create_embedding().embeddings()
        )
        self.texts = self._texts()

    def _texts(self) -> list[str]:
        documents = Corpus(BenchmarkDataset.open()).load(kinds=self.kinds)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap,
            separators=ChunkingStrategy.SEPARATORS,
            keep_separator="end",
        )
        return [chunk.page_content for chunk in splitter.split_documents(documents)]

    def measure(self, workers: int) -> dict[str, float]:
        """Embed all texts with ``workers`` and return timings.

        Args:
            workers: Worker threads (1 = sequential).

        Returns:
            ``{"workers", "seconds", "chunks_per_s", "cosine_checksum"}`` — the
            checksum is the sum of the first vector components so the vectors of
            each run can be compared for equality.
        """
        embedder = ParallelEmbedder(
            self._embedding_factory(), batch_size=self.batch_size, workers=workers
        )
        start = time.perf_counter()
        vectors = embedder.embed_documents(self.texts)
        seconds = time.perf_counter() - start
        checksum = sum(vector[0] for vector in vectors) if vectors else 0.0
        return {
            "workers": float(workers),
            "seconds": seconds,
            "chunks_per_s": (len(self.texts) / seconds) if seconds else 0.0,
            "cosine_checksum": checksum,
        }

    def run(self, workers: tuple[int, ...]) -> list[dict[str, float]]:
        """Measure each worker count and print a table."""
        print(f"embedding throughput: {len(self.texts)} chunks, batch={self.batch_size}\n")
        print(f"  {'workers':>7} {'seconds':>8} {'chunks/s':>9} {'checksum':>18}")
        rows = []
        for count in workers:
            result = self.measure(count)
            rows.append(result)
            print(
                f"  {int(result['workers']):>7} {result['seconds']:>8.2f} "
                f"{result['chunks_per_s']:>9.2f} {result['cosine_checksum']:>18.4f}"
            )
        if rows:
            sequential = rows[0]["seconds"]
            if len(rows) > 1:
                print()
                print(f"  speedup vs workers=1: {sequential / rows[-1]['seconds']:.2f}x "
                      f"(at workers={int(rows[-1]['workers'])})")
            checksums = {round(row["cosine_checksum"], 4) for row in rows}
            print(
                "  vectors identical across worker counts: "
                + ("yes" if len(checksums) == 1 else "NO — investigate")
            )
        return rows


class ThroughputCli:
    """Parses the throughput command line and runs a ``ThroughputRunner``."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Measure embedding throughput at several worker counts (needs Ollama).",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("--workers", nargs="*", type=int, default=list(DEFAULT_WORKERS))
        self._parser.add_argument("--kinds", nargs="*", default=None)
        self._parser.add_argument("--batch-size", type=int, default=16)

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        ThroughputRunner(kinds=args.kinds, batch_size=args.batch_size).run(tuple(args.workers))
