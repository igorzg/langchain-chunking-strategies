"""End-to-end plumbing: index chunks, retrieve, score.

``RetrievalPipeline`` is the thin seam between a vector store and the
evaluator. It exists so a strategy can index and score without knowing which
store or embedding model is in play.
"""

from __future__ import annotations

from langchain_core.documents import Document

from .embeddings import EmbeddingProvider
from .evaluate import Evaluator, RetrievalMetrics
from .vectorstore import VectorStore


class RetrievalPipeline:
    """Indexes chunks into a vector store and scores retrieval against it."""

    def __init__(
        self,
        *,
        embeddings: EmbeddingProvider,
        store: VectorStore,
        evaluator: Evaluator,
    ) -> None:
        """Initialise the pipeline.

        Args:
            embeddings: Provider supplying the embedding model. Held for
            reference; the store is what actually embeds.
            store: Vector store to index into and query.
            evaluator: Scores the store's retriever.
        """
        self.embeddings = embeddings
        self.store = store
        self.evaluator = evaluator

    def index(self, chunks: list[Document]) -> None:
        """Embed and write the chunks into the store.

        Args:
            chunks: Documents to index.
        """
        self.store.add(chunks)

    def score(
        self, kinds: list[str] | None = None, split: str | None = None, k: int = 5
    ) -> RetrievalMetrics | None:
        """Score the store against the evaluation cases.

        Args:
            kinds: Restrict to cases of these corpus kinds, so a strategy is
                only judged on the documents it indexed. ``None`` means all.
            split: Restrict to one evaluation split, ``dev`` or ``test``.
                ``None`` scores both.
            k: How many chunks per query count as a hit.

        Returns:
            The metrics, or ``None`` when no cases match the given kinds —
            which the caller should report rather than treat as a zero score.
        """
        cases = self.evaluator.load(kinds=kinds, split=split)
        if not cases:
            return None
        return self.evaluator.score(self.store.retriever(k), cases, k=k)