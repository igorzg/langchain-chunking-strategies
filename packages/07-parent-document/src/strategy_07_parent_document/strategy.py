"""Parent document retrieval.

Small chunks match precisely; large chunks give the LLM enough to answer. This
pattern gives you both:

1. Split documents into large parent chunks and store them.
2. Split each parent into small child chunks and embed only those.
3. Search the children.
4. Return the matching parents.

Good for answers that depend on surrounding text — contracts, manuals,
research papers. The trade-off is a second store to maintain and more tokens
per prompt.

Import path: since LangChain v1 this retriever lives in ``langchain-classic``.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy, SettingsParser
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter as Splitter


class ParentDocumentStrategy(ChunkingStrategy):
    """Searches small child chunks and returns their larger parents.

    This strategy overrides ``run`` because its flow differs from the
    default: indexing goes through a retriever that maintains both a child
    vector store and a parent docstore, rather than through a plain store.

    Class attributes:
        name: ``strategy-07-parent-document``.
        title: ``07 Parent document``.
        description: Shown in ``--help``.
        default_chunk_size: 400 characters for child chunks.
        default_overlap: 40 characters for child chunks.
    """

    name: ClassVar[str] = "strategy-07-parent-document"
    title: ClassVar[str] = "07 Parent document"
    description: ClassVar[str] = "Search small child chunks and return their larger parents."

    default_chunk_size: ClassVar[int] = 400
    default_overlap: ClassVar[int] = 40

    def configure(self, parser: SettingsParser) -> None:
        """Add the parent chunk size option.

        Args:
            parser: Parser to add ``--parent-chunk-size`` to. The value arrives
                in ``settings.extras``.
        """
        parser.add_argument(
            "--parent-chunk-size",
            type=int,
            default=2000,
            help="size of the stored parent chunks",
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split into child chunks, for the chunk-only report.

        The retriever performs the real parent/child split during indexing, so
        this exists only so ``--mode chunk`` has something to report.

        Args:
            documents: Corpus documents to split.

        Returns:
            Child chunks at ``chunk_size`` with ``chunk_overlap``.
        """
        # Chunk mode only reports; the real split happens inside the retriever.
        child = Splitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
        )
        return child.split_documents(documents)

    def benchmark_retriever(self, k: int):
        """Build the parent-document retriever for the common benchmark.

        Overrides the base class because indexing goes through
        ``ParentDocumentRetriever`` (children embedded, parents returned)
        rather than a plain vector store.

        Args:
            k: Unused here; the retriever returns parents at whatever size the
                child search matched, and the benchmark truncates to ``k``.

        Returns:
            A ``(retriever, note)`` tuple flagging the returned-unit caveat.
        """
        documents = self.corpus.load(kinds=self.settings.kinds)
        pipeline = self.build_pipeline()
        parent_size = self.settings.extras.get("parent_chunk_size", 2000)
        retriever, docstore = self._build_retriever(documents, pipeline, parent_size)
        self._benchmark_store = pipeline.store
        self._benchmark_chunks = self._docstore_documents(docstore)
        return retriever, "returns parent chunks (children deduplicated)"

    def _build_retriever(self, documents, pipeline, parent_size: int):
        """Build the retriever with parent ids linked to child chunks.

        Parents are split and enriched first so each has a stable
        ``chunk_id``; those ids become the docstore keys and, through
        ``id_key="parent_id"``, the ``parent_id`` metadata on every child
        chunk stored in the vector store. ``child_metadata_fields`` keeps the
        child payload to source/kind, so a child does not inherit the parent's
        chunk id.
        """
        import time

        started = time.perf_counter()
        parents = Splitter(chunk_size=parent_size, chunk_overlap=0).split_documents(documents)
        parents = self._enrich(parents, documents)
        self._benchmark_chunk_seconds = time.perf_counter() - started
        ids = [parent.metadata["chunk_id"] for parent in parents]

        docstore = InMemoryStore()
        retriever = ParentDocumentRetriever(
            vectorstore=pipeline.store.vector_store,
            docstore=docstore,
            id_key="parent_id",
            child_metadata_fields=["source", "kind"],
            child_splitter=Splitter(
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.overlap,
            ),
            parent_splitter=None,
        )
        retriever.add_documents(parents, ids=ids)
        return retriever, docstore

    @staticmethod
    def _docstore_documents(docstore: InMemoryStore) -> list[Document]:
        """Return the parent documents stored in the docstore.

        Used by the operational profiler for chunk token statistics: the
        returned units are the stored parents, not the embedded children.
        """
        keys = list(docstore.yield_keys())
        if not keys:
            return []
        return [doc for doc in docstore.mget(keys) if doc is not None]

    def run(self) -> None:
        """Run the parent-document flow.

        In chunk mode this prints the configured child and parent sizes and
        stops, since no services are needed. Otherwise it builds the retriever,
        indexes the corpus through it, and scores retrieval against the
        evaluation cases.

        Notes:
            Scoring calls the retriever directly, so retrieved documents are
            parents rather than children. That is the point of the pattern, but
            it means the reported chunk count is the number of source documents.
        """
        documents = self.corpus.load(kinds=self.settings.kinds)

        if self.settings.mode == "chunk":
            print(f"{len(documents)} documents would be split into")
            print(
                f"  child chunks of {self.settings.chunk_size} characters "
                f"(overlap {self.settings.overlap}) - these are embedded"
            )
            print(
                f"  parent chunks of {self.settings.extras['parent_chunk_size']} characters "
                f"- these are stored and returned"
            )
            print("\nUse --mode index, retrieve or all to run the end-to-end pipeline.")
            return

        pipeline = self.build_pipeline()
        parent_size = self.settings.extras.get("parent_chunk_size", 2000)
        retriever, _docstore = self._build_retriever(documents, pipeline, parent_size)
        print(f"indexed {len(documents)} documents: children embedded, parents stored")

        cases = self.evaluator.load(kinds=self.settings.kinds, split=self.settings.split)
        if not cases:
            print("no evaluation cases for the selected kinds; skipping scoring")
            return
        metrics = self.evaluator.score(retriever, cases, k=self.settings.k)
        self.reporter.print_metrics(self.name, len(documents), metrics, self.settings.k)