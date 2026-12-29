"""Controlled ablation studies on the sample corpus.

Each ablation changes one thing and reports the same retrieval + context-quality
metrics, so the effect of that component is isolated:

- ``chunk-size``         — recursive splitter at 300 / 500 / 800 / 1000 chars.
- ``overlap``            — fixed size, overlap 0 / 10% / 20%: does overlap buy
                           quality or just redundant context?
- ``rerank``             — same chunks, with and without ``LexicalReranker``.
- ``parent``             — parent-document retrieval vs recursive chunks.
- ``late``               — late chunking vectors vs standard chunk vectors,
                           same chunks, same questions, same retrieval depth.
- ``embedding``          — same chunks, different embedding models.
- ``semantic-threshold`` — semantic chunker at several breakpoint thresholds.
- ``separators``         — recursive splitter with different separator configs.
- ``parent-size``        — parent chunk size for the parent-document strategy.
- ``semantic-vs-recursive`` — semantic chunking vs recursive chunking on the
                           same corpus and questions (the strategy head-to-head).
- ``hybrid``             — dense retrieval vs dense + BM25 fused with RRF.

All ablations share the same documents, question set, embedding model and
retrieval depth. Usage::

    uv run chunking-ablation                 # all ablations
    uv run chunking-ablation --which overlap
"""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from chunking_core import (
    BM25Index,
    BenchmarkDataset,
    Corpus,
    Evaluator,
    HybridRetriever,
    LexicalReranker,
    OllamaEmbeddingProvider,
    ProviderRegistry,
    QdrantStore,
    RerankingRetriever,
    Settings,
)
from chunking_core.strategy import ChunkingStrategy
from benchmark.main import DEFAULT_KINDS

# Columns shown for every ablation variant.
COLUMNS: tuple[tuple[str, str], ...] = (
    ("hit_rate", "hit"),
    ("mrr", "mrr"),
    ("ndcg", "ndcg"),
    ("retrieved_tokens", "tokens"),
    ("context_redundancy", "redundancy"),
)

DEFAULT_SIZES: tuple[int, ...] = (300, 500, 800, 1000)
DEFAULT_OVERLAPS: tuple[float, ...] = (0.0, 0.1, 0.2)
DEFAULT_EMBEDDING_MODELS: tuple[str, ...] = ("nomic-embed-text", "all-minilm", "mxbai-embed-large")
DEFAULT_SEMANTIC_THRESHOLDS: tuple[float, ...] = (70.0, 80.0, 90.0, 95.0)
DEFAULT_SEPARATOR_VARIANTS: tuple[tuple[str, list[str]], ...] = (
    ("default (para,line,sent,word,char)", ["\n\n", "\n", ". ", " ", ""]),
    ("paragraph,line only", ["\n\n", "\n"]),
    ("no character fallback", ["\n\n", "\n", ". ", " "]),
    ("line first", ["\n", "\n\n", " ", ""]),
)
DEFAULT_PARENT_SIZES: tuple[int, ...] = (1000, 2000, 3000, 4000)


@dataclass(frozen=True)
class AblationRow:
    """One variant's metrics in an ablation."""

    variant: str
    metrics: dict[str, float]


class AblationRunner:
    """Runs the ablations against the live Qdrant + Ollama stack."""

    def __init__(
        self,
        *,
        kinds: list[str] | None = None,
        split: str | None = "test",
        k: int = 5,
        dataset: str | None = None,
    ) -> None:
        self.kinds = kinds or list(DEFAULT_KINDS)
        self.split = split
        self.k = k
        self.dataset_spec = dataset
        self.dataset = BenchmarkDataset.open(dataset)
        self.evaluator = Evaluator(dataset=self.dataset)
        self.cases = self.evaluator.load(kinds=self.kinds, split=split)

    def _chunks(self, *, size: int, overlap: int, separators=None) -> list:
        documents = Corpus(self.dataset).load(kinds=self.kinds)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=separators or ChunkingStrategy.SEPARATORS,
            keep_separator="end",
        )
        return splitter.split_documents(documents)

    def _evaluate(self, chunks, collection: str, retriever=None, embeddings=None):
        """Index chunks, score with ``retriever`` (or the store's), drop the store."""
        embeddings = (
            embeddings if embeddings is not None
            else ProviderRegistry.create_embedding().embeddings()
        )
        store = QdrantStore(embeddings, collection, reset=True)
        store.add(chunks)
        try:
            active = retriever or store.retriever(self.k)
            return self.evaluator.score(active, self.cases, k=self.k)
        finally:
            store.drop()

    @staticmethod
    def _row(variant: str, metrics) -> AblationRow:
        return AblationRow(variant=variant, metrics={key: float(getattr(metrics, key)) for key, _ in COLUMNS})

    def chunk_size(self, sizes: tuple[int, ...] = DEFAULT_SIZES) -> list[AblationRow]:
        """Recursive splitter at several chunk sizes (no overlap)."""
        rows = []
        for size in sizes:
            chunks = self._chunks(size=size, overlap=0)
            metrics = self._evaluate(chunks, f"ablation-size-{size}")
            rows.append(self._row(f"size={size}", metrics))
        return rows

    def overlap(self, size: int = 800, overlaps: tuple[float, ...] = DEFAULT_OVERLAPS) -> list[AblationRow]:
        """Fixed chunk size, varying overlap: quality vs redundant context."""
        rows = []
        for fraction in overlaps:
            chunks = self._chunks(size=size, overlap=int(size * fraction))
            metrics = self._evaluate(chunks, f"ablation-overlap-{int(fraction * 100)}")
            rows.append(self._row(f"size={size} overlap={fraction:.0%}", metrics))
        return rows

    def rerank(self, size: int = 800, overlap: int = 120) -> list[AblationRow]:
        """Same chunks: plain retrieval vs lexical reranking of the top 10."""
        chunks = self._chunks(size=size, overlap=overlap)
        embeddings = ProviderRegistry.create_embedding().embeddings()
        store = QdrantStore(embeddings, "ablation-rerank", reset=True)
        store.add(chunks)
        try:
            plain = self.evaluator.score(store.retriever(self.k), self.cases, k=self.k)
            reranked_retriever = RerankingRetriever(
                store.retriever(10), LexicalReranker(), top_n=self.k, retrieve_k=10
            )
            reranked = self.evaluator.score(reranked_retriever, self.cases, k=self.k)
        finally:
            store.drop()
        return [self._row("no rerank", plain), self._row("lexical rerank", reranked)]

    def hybrid(self, size: int = 800, overlap: int = 120) -> list[AblationRow]:
        """Same chunks: dense retrieval vs dense + BM25 fused with RRF.

        Both variants query the same Qdrant collection; the hybrid adds a BM25
        index over the same chunks and fuses the two rankings. Retrieval depth
        and candidates (10) are held identical.
        """
        chunks = self._chunks(size=size, overlap=overlap)
        embeddings = ProviderRegistry.create_embedding().embeddings()
        store = QdrantStore(embeddings, "ablation-hybrid", reset=True)
        store.add(chunks)
        try:
            dense = self.evaluator.score(store.retriever(self.k), self.cases, k=self.k)
            hybrid_retriever = HybridRetriever(
                store.retriever(10),
                BM25Index(chunks),
                k=self.k,
                candidates=10,
            )
            hybrid = self.evaluator.score(hybrid_retriever, self.cases, k=self.k)
        finally:
            store.drop()
        return [self._row("dense only", dense), self._row("dense + bm25 (rrf)", hybrid)]

    def _strategy_retriever(self, module: str, class_name: str, extras=None, **mode):
        cls = getattr(importlib.import_module(module), class_name)
        strategy = cls(
            Settings(
                mode="index", kinds=self.kinds, split=self.split, k=self.k,
                reset=True, extras=extras or {}, dataset=self.dataset_spec,
            )
        )
        retriever_result = strategy.benchmark_retriever(self.k, **mode)
        return strategy, retriever_result[0]

    def parent(self) -> list[AblationRow]:
        """Parent-document retrieval vs recursive chunks on the same questions."""
        rows = []
        for module, class_name, label in (
            ("strategy_02_recursive.strategy", "RecursiveStrategy", "recursive chunks"),
            ("strategy_07_parent_document.strategy", "ParentDocumentStrategy", "parent document"),
        ):
            strategy, retriever = self._strategy_retriever(module, class_name)
            try:
                metrics = self.evaluator.score(retriever, self.cases, k=self.k)
            finally:
                strategy.cleanup_benchmark()
            rows.append(self._row(label, metrics))
        return rows

    def late(self) -> list[AblationRow]:
        """Late-chunking vectors vs standard chunk vectors, same chunks/queries."""
        rows = []
        for mode in ("standard", "late"):
            strategy, retriever = self._strategy_retriever(
                "strategy_08_late_chunking.strategy", "LateChunkingStrategy", mode=mode
            )
            try:
                metrics = self.evaluator.score(retriever, self.cases, k=self.k)
            finally:
                strategy.cleanup_benchmark()
            rows.append(self._row(f"{mode} chunk vectors", metrics))
        return rows

    def embedding_model(
        self, models: tuple[str, ...] = DEFAULT_EMBEDDING_MODELS
    ) -> list[AblationRow]:
        """Same chunks, same queries, different embedding models.

        Isolates the embedding model from chunking: chunks are the recursive
        800/120 split for every model; only the vectoriser changes. Models are
        served by the same Ollama instance, so latency differences reflect the
        model's size, not the transport.
        """
        import re

        chunks = self._chunks(size=800, overlap=120)
        rows = []
        for model in models:
            embeddings = OllamaEmbeddingProvider(model=model).embeddings()
            safe = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
            metrics = self._evaluate(chunks, f"ablation-embed-{safe}", embeddings=embeddings)
            rows.append(self._row(model, metrics))
        return rows

    def semantic_threshold(
        self, thresholds: tuple[float, ...] = DEFAULT_SEMANTIC_THRESHOLDS
    ) -> list[AblationRow]:
        """Semantic chunker at several breakpoint threshold percentiles.

        Lower thresholds break more often (more, smaller chunks).
        """
        cls = getattr(
            importlib.import_module("strategy_06_semantic.strategy"), "SemanticStrategy"
        )
        rows = []
        for threshold in thresholds:
            strategy = cls(
                Settings(
                    kinds=self.kinds,
                    extras={"threshold": threshold, "threshold_type": "percentile"},
                )
            )
            chunks = strategy.chunk()
            metrics = self._evaluate(chunks, f"ablation-semantic-{int(threshold)}")
            rows.append(self._row(f"threshold={threshold:.0f}", metrics))
        return rows

    def separators(
        self, variants: tuple[tuple[str, list[str]], ...] = DEFAULT_SEPARATOR_VARIANTS
    ) -> list[AblationRow]:
        """Recursive splitter with different separator priority configurations."""
        rows = []
        for index, (label, seps) in enumerate(variants):
            chunks = self._chunks(size=800, overlap=120, separators=seps)
            metrics = self._evaluate(chunks, f"ablation-sep-{index}")
            rows.append(self._row(label, metrics))
        return rows

    def parent_size(self, sizes: tuple[int, ...] = DEFAULT_PARENT_SIZES) -> list[AblationRow]:
        """Parent-document strategy at several parent chunk sizes (child 400/40)."""
        rows = []
        for size in sizes:
            strategy, retriever = self._strategy_retriever(
                "strategy_07_parent_document.strategy",
                "ParentDocumentStrategy",
                extras={"parent_chunk_size": size},
            )
            try:
                metrics = self.evaluator.score(retriever, self.cases, k=self.k)
            finally:
                strategy.cleanup_benchmark()
            rows.append(self._row(f"parent={size}", metrics))
        return rows

    def semantic_vs_recursive(self) -> list[AblationRow]:
        """Semantic chunking vs recursive chunking, same corpus and questions.

        Recursive runs at its default 800/120 split; semantic runs at its
        default 95th-percentile breakpoint. Both index into Qdrant with the
        same embedding model and are scored on the same cases at the same k.
        """
        rows = []
        recursive = self._evaluate(
            self._chunks(size=800, overlap=120), "ablation-svsr-recursive"
        )
        rows.append(self._row("recursive 800/120", recursive))

        cls = getattr(
            importlib.import_module("strategy_06_semantic.strategy"), "SemanticStrategy"
        )
        strategy = cls(
            Settings(
                kinds=self.kinds,
                extras={"threshold": 95.0, "threshold_type": "percentile"},
            )
        )
        semantic_chunks = strategy.chunk()
        semantic = self._evaluate(semantic_chunks, "ablation-svsr-semantic")
        rows.append(self._row("semantic p95", semantic))
        return rows

    def print_rows(self, title: str, rows: list[AblationRow]) -> None:
        """Print an ablation table."""
        print(f"\n== ablation: {title} ==\n")
        header = f"  {'variant':28} " + " ".join(f"{label:>9}" for _, label in COLUMNS)
        print(header)
        for row in rows:
            cells = " ".join(f"{row.metrics[key]:>9.3f}" if key != "retrieved_tokens"
                             else f"{row.metrics[key]:>9.0f}" for key, _ in COLUMNS)
            print(f"  {row.variant:28} {cells}")


class AblationCli:
    """Parses the ablation command line and runs the chosen studies."""

    CHOICES = (
        "all",
        "chunk-size",
        "overlap",
        "rerank",
        "parent",
        "late",
        "embedding",
        "semantic-threshold",
        "separators",
        "parent-size",
        "semantic-vs-recursive",
        "hybrid",
    )

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Controlled ablation studies on the sample corpus.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("--which", choices=self.CHOICES, default="all")
        self._parser.add_argument("--kinds", nargs="*", default=None)
        self._parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
        self._parser.add_argument(
            "--dataset", default=None, help="benchmark dataset name or path (default demo)"
        )
        self._parser.add_argument("--k", type=int, default=5)
        self._parser.add_argument(
            "--models",
            nargs="*",
            default=list(DEFAULT_EMBEDDING_MODELS),
            help="Ollama embedding models for the embedding ablation",
        )

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        split = None if args.split == "all" else args.split
        runner = AblationRunner(kinds=args.kinds, split=split, k=args.k, dataset=args.dataset)
        selected = (
            ("chunk-size", "chunk-size", runner.chunk_size),
            ("overlap", "overlap vs redundancy", runner.overlap),
            ("rerank", "rerank", runner.rerank),
            ("parent", "parent document vs recursive", runner.parent),
            ("late", "late chunking vs standard vectors", runner.late),
            ("embedding", "embedding model", lambda: runner.embedding_model(tuple(args.models))),
            ("semantic-threshold", "semantic threshold", runner.semantic_threshold),
            ("separators", "separators", runner.separators),
            ("parent-size", "parent chunk size", runner.parent_size),
            ("semantic-vs-recursive", "semantic vs recursive", runner.semantic_vs_recursive),
            ("hybrid", "dense vs hybrid", runner.hybrid),
        )
        for choice, title, method in selected:
            if args.which != "all" and args.which != choice:
                continue
            runner.print_rows(title, method())
