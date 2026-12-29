"""A simple lexical reranker for the reranking ablation.

Not a production cross-encoder — a deterministic token-overlap reranker. It
exists so the ablation can measure retrieval with and without a reranking stage
using the same chunks, questions and embedding model. Anything implementing
:class:`Reranker` can be swapped in.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from langchain_core.documents import Document

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "for", "and", "or", "it", "this", "that", "these", "those",
        "what", "which", "who", "when", "where", "how", "does", "do", "did",
        "with", "as", "at", "by", "from", "than", "then",
    }
)


class Reranker(ABC):
    """Reorders candidate documents for a query."""

    @abstractmethod
    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]:
        """Return the best ``top_n`` documents, most relevant first."""


class LexicalReranker(Reranker):
    """Scores candidates by content-token overlap with the query, stably.

    Ties keep their original order (earlier candidates stay ahead), so the
    reranker never hurts documents the retriever already ranked well.
    """

    @staticmethod
    def content_tokens(text: str) -> set[str]:
        """Lower-case alphanumeric tokens with stopwords removed."""
        return {token for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS}

    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]:
        """Rerank by overlap count, stable on ties.

        Args:
            query: The query.
            documents: Candidate documents in retrieval order.
            top_n: How many to return.

        Returns:
            The top ``top_n`` documents by overlap with the query.
        """
        query_tokens = self.content_tokens(query)
        if not query_tokens:
            return documents[:top_n]
        scored = [
            (len(query_tokens & self.content_tokens(doc.page_content)), index, doc)
            for index, doc in enumerate(documents)
        ]
        # Sort by score descending, original index ascending for stable ties.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [doc for _, _, doc in scored[:top_n]]


class RerankingRetriever:
    """Wraps a retriever and reranks its results before returning the top ``top_n``.

    Args:
        retriever: Base retriever with ``invoke(question)``.
        reranker: Reranker applied to ``retrieve_k`` candidates.
        top_n: Number returned to the caller.
        retrieve_k: How many candidates the base retriever fetches.
    """

    def __init__(
        self,
        retriever,
        reranker: Reranker,
        *,
        top_n: int = 5,
        retrieve_k: int = 10,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.top_n = top_n
        self.retrieve_k = retrieve_k

    def invoke(self, question: str) -> list[Document]:
        """Retrieve ``retrieve_k`` candidates, rerank them, return ``top_n``."""
        candidates = self.retriever.invoke(question)[: self.retrieve_k]
        return self.reranker.rerank(question, candidates, self.top_n)
