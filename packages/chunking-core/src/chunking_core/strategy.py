"""Base class for the chunking strategy examples.

``ChunkingStrategy`` is a template method: it owns the whole run — load
the corpus, split, report, index, retrieve, score — and calls back into the
subclass at the one point that differs between strategies, ``split``.

Writing a new example means subclassing and overriding ``split()``::

    class MyStrategy(ChunkingStrategy):
        name = "strategy-09-mine"
        title = "09 Mine"
        description = "What this strategy does."
        default_chunk_size = 800
        default_overlap = 120

        def split(self, documents):
            return MySplitter(chunk_size=self.settings.chunk_size).split_documents(documents)

The console script then points at ``MyStrategy.main``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from langchain_core.documents import Document

from .config import Settings, SettingsParser
from .corpus import Corpus
from .providers import ProviderRegistry
from .evaluate import Evaluator
from .pipeline import RetrievalPipeline
from .report import ChunkReporter
from .vectorstore import QdrantStore


class ChunkingStrategy(ABC):
    """Template for a chunking strategy example.

    Subclasses declare their command line defaults and implement ``split``.
    The base class owns corpus loading, reporting, indexing and scoring, so an
    example only has to say how it chunks.

    Two hooks cover strategies that do not fit the default shape:

    ``configure``
        Add strategy-specific command line options. Their values arrive in
        ``Settings.extras``.
    ``run``
        Replace the whole flow. Used by the parent-document example, which
        indexes through a retriever rather than a plain store, and by the late
        chunking example, which needs no vector store at all.

    Class attributes:
        name: Command line program name, also used as the Qdrant collection
            suffix. Must be unique across examples.
        title: Heading printed above the chunk report.
        description: One-line description shown in ``--help``.
        default_chunk_size: Default for ``--chunk-size``, or ``None`` to omit
            the option entirely.
        default_overlap: Default for ``--overlap``, or ``None`` to omit it.
        default_kinds: Corpus kinds this strategy cares about. Empty means all.
        SEPARATORS: Separator priority for recursive splitting.
    """

    #: command line program name, also used as the Qdrant collection suffix
    name: ClassVar[str]
    #: heading printed above the chunk report
    title: ClassVar[str]
    #: one-line description shown in --help
    description: ClassVar[str]

    #: default for --chunk-size; None omits the option
    default_chunk_size: ClassVar[int | None] = None
    #: default for --overlap; None omits the option
    default_overlap: ClassVar[int | None] = None
    #: corpus kinds this strategy uses; empty means all
    default_kinds: ClassVar[tuple[str, ...]] = ()

    #: separator priority for recursive splitting: paragraph, line, sentence, word, character
    SEPARATORS: ClassVar[list[str]] = ["\n\n", "\n", ". ", " ", ""]

    @property
    def separators(self) -> list[str]:
        """Separator priority for recursive splitting.

        Uses the ``--separators`` option (stored in ``settings.extras``) when
        given, otherwise the class-level :data:`SEPARATORS` default.
        """
        override = self.settings.extras.get("separators")
        return list(override) if override else list(self.SEPARATORS)

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialise the collaborators a run needs.

        Args:
            settings: Options to use. When omitted, defaults are installed so
                the object is usable for programmatic runs; ``run_from_cli``
                replaces them with parsed values.
        """
        self.settings = settings or Settings()
        # Apply the strategy's declared defaults when the settings do not carry
        # explicit values, so programmatic construction (not just the CLI)
        # behaves like the command line.
        if self.settings.chunk_size is None:
            self.settings.chunk_size = self.default_chunk_size
        if self.settings.overlap is None:
            self.settings.overlap = self.default_overlap
        self.corpus, self.evaluator = self._dataset_inputs(self.settings)
        self.reporter = ChunkReporter()

    # ---- command line ----

    def build_parser(self) -> SettingsParser:
        """Build the command line parser for this strategy.

        Returns:
            A parser pre-populated with the shared options and whatever
            ``configure`` adds.
        """
        parser = SettingsParser(
            prog=self.name,
            description=self.description,
            chunk_size=self.default_chunk_size,
            overlap=self.default_overlap,
            kinds=list(self.default_kinds) or None,
        )
        self.configure(parser)
        return parser

    def configure(self, parser: SettingsParser) -> None:
        """Add strategy-specific command line options.

        Override this when a strategy needs options beyond the shared set. The
        parsed values are available in ``Settings.extras``.

        Args:
            parser: The parser to add options to.
        """

    @classmethod
    def main(cls) -> None:
        """Console script entry point.

        Constructs the strategy and runs it against ``sys.argv``.
        """
        cls().run_from_cli()

    @staticmethod
    def _dataset_inputs(settings: "Settings") -> tuple[Corpus, Evaluator]:
        """Build the corpus and evaluator from a benchmark dataset.

        The dataset comes from ``--dataset``, else ``CHUNKING_DATASET``, else
        the built-in ``datasets/demo``.
        """
        from .dataset import BenchmarkDataset

        dataset = BenchmarkDataset.open(settings.dataset)
        return Corpus(dataset), Evaluator(dataset=dataset)

    def run_from_cli(self, argv: list[str] | None = None) -> None:
        """Parse the command line and run.

        Args:
            argv: Arguments to parse. ``None`` means ``sys.argv[1:]``.
        """
        self.settings = self.build_parser().parse(argv)
        self.corpus, self.evaluator = self._dataset_inputs(self.settings)
        self.run()

    # ---- pipeline ----

    @abstractmethod
    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents into chunks using this strategy's technique.

        This is the one method a subclass must implement.

        Args:
            documents: Corpus documents to split, already filtered by kind.

        Returns:
            The resulting chunks, in the order they should be reported.
        """

    def chunk(self) -> list[Document]:
        """Load the corpus, split it, and attach integrity metadata.

        Returns:
            Chunks produced by :meth:`split` and enriched by :meth:`_enrich`
            (stable IDs, offsets, content hash, strategy and configuration).
        """
        documents = self.corpus.load(kinds=self.settings.kinds)
        return self._enrich(self.split(documents), documents)

    def chunking_config(self) -> dict:
        """Return the strategy's serialisable configuration.

        Includes the resolved chunk size and overlap plus any strategy-specific
        options from ``settings.extras``. Used to stamp provenance onto chunks.
        """
        config: dict = {
            "chunk_size": self.settings.chunk_size,
            "overlap": self.settings.overlap,
        }
        config.update(self.settings.extras)
        return config

    def _enrich(self, chunks: list[Document], documents: list[Document]) -> list[Document]:
        """Attach stable identifiers and provenance to freshly split chunks.

        Args:
            chunks: Raw output of :meth:`split`.
            documents: The source documents those chunks came from.

        Returns:
            The enriched chunks (mutated in place and returned).
        """
        from .metadata import MetadataEnricher

        return MetadataEnricher(strategy=self.name, config=self.chunking_config()).enrich(
            chunks, documents
        )

    def describe(self, chunks: list[Document]) -> None:
        """Print strategy-specific detail after the chunk report.

        Override to surface anything the report does not show, such as heading
        metadata. The default does nothing.

        Args:
            chunks: The chunks that were reported.
        """

    def build_pipeline(self) -> RetrievalPipeline:
        """Wire up embeddings, vector store and evaluator.

        Returns:
            A pipeline bound to this strategy's collection. Constructing it
            connects to Qdrant, so this fails when no server is running.
        """
        embeddings = ProviderRegistry.create_embedding()
        collection = self.settings.collection or QdrantStore.collection_name(self.name)
        return RetrievalPipeline(
            embeddings=embeddings,
            store=QdrantStore(
                embeddings.embeddings(),
                collection,
                reset=self.settings.reset,
            ),
            evaluator=self.evaluator,
        )

    def index_and_score(self, chunks: list[Document]) -> None:
        """Index the chunks and report retrieval scores.

        Skips indexing in ``retrieve`` mode, which assumes the collection is
        already populated.

        Args:
            chunks: Chunks to index.
        """
        pipeline = self.build_pipeline()
        if self.settings.mode != "retrieve":
            print(f"\nindexing {len(chunks)} chunks into '{pipeline.store.collection}' ...")
            pipeline.index(chunks)

        metrics = pipeline.score(
            kinds=self.settings.kinds, split=self.settings.split, k=self.settings.k
        )
        if metrics is None:
            print("no evaluation cases for the selected kinds; skipping scoring")
            return
        self.reporter.print_metrics(self.name, len(chunks), metrics, self.settings.k)

    def benchmark_retriever(self, k: int):
        """Build the retriever used by the common benchmark.

        The default path indexes this strategy's chunks into Qdrant and returns
        a similarity retriever. Strategies whose retrieval differs override
        this: parent-document returns larger parents, late chunking returns an
        in-memory retriever over precomputed late vectors. Call
        :meth:`cleanup_benchmark` afterwards to release the store.

        Args:
            k: How many results each query returns.

        Returns:
            A ``(retriever, note)`` tuple. ``note`` is an empty string for the
            default path, or a short caveat the benchmark table prints.
        """
        import time

        started = time.perf_counter()
        chunks = self.chunk()
        self._benchmark_chunk_seconds = time.perf_counter() - started

        pipeline = self.build_pipeline()
        pipeline.index(chunks)
        self._benchmark_store = pipeline.store
        self._benchmark_chunks = chunks
        return pipeline.store.retriever(k), ""

    def benchmark_store_stats(self) -> dict[str, int]:
        """Return storage statistics for the benchmark store, when there is one.

        Returns:
            ``points`` and ``vector_bytes``; zeroes for in-memory strategies
            such as late chunking that do not use a vector store.
        """
        store = getattr(self, "_benchmark_store", None)
        stats = getattr(store, "stats", None)
        if stats is None:
            return {"points": 0, "vector_bytes": 0}
        return stats()

    def cleanup_benchmark(self) -> None:
        """Release the store created by :meth:`benchmark_retriever`."""
        store = getattr(self, "_benchmark_store", None)
        if store is not None:
            store.drop()
            self._benchmark_store = None
        self._benchmark_chunks = []

    def run(self) -> None:
        """Run the full flow: chunk, report, then index and score if asked.

        Override this only when the flow itself differs; most strategies need
        just ``split``.
        """
        chunks = self.chunk()
        self.reporter.print_chunks(self.title, chunks, show=self.settings.show)
        self.describe(chunks)
        if self.settings.mode != "chunk":
            self.index_and_score(chunks)