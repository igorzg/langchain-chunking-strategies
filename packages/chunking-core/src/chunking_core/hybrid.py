"""Hybrid retrieval: dense vectors fused with BM25 lexically.

Dense retrieval finds paraphrases but can miss exact identifiers; BM25 finds
exact terms but misses synonyms. Hybrid retrieval runs both and merges the two
ranked lists with Reciprocal Rank Fusion (RRF), which needs no score
normalisation: each document scores ``sum(1 / (rrf_k + rank))`` over the lists
it appears in.

Pieces:

- :class:`BM25Index` — Okapi BM25 over a list of chunks (tokenised text, no
  external dependency).
- :class:`HybridRetriever` — a ``retriever.invoke(question)`` that queries a
  dense retriever and the BM25 index, fuses the ranks and returns the top ``k``.
"""

from __future__ import annotations

import math
import re
from collections import Counter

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


class BM25Index:
    """Okapi BM25 over a list of documents.

    Args:
        documents: The chunks to index.
        k1: Term-frequency saturation (1.2–2.0 is typical).
        b: Length-normalisation weight (0 = none, 1 = full).
    """

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._tokens = [self.tokenize(doc.page_content) for doc in self.documents]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._avgdl = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._df: Counter[str] = Counter()
        for tokens in self._tokens:
            self._df.update(set(tokens))

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lower-case alphanumeric tokens with stopwords removed."""
        return [token for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS]

    def idf(self, term: str) -> float:
        """Inverse document frequency of a term (positive, smoothed)."""
        n = len(self.documents)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str, index: int) -> float:
        """BM25 score of document ``index`` for a query."""
        query_terms = self.tokenize(query)
        if not query_terms or self._avgdl == 0.0:
            return 0.0
        counts = Counter(self._tokens[index])
        length = self._lengths[index]
        total = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            denominator = tf + self.k1 * (1.0 - self.b + self.b * length / self._avgdl)
            total += self.idf(term) * (tf * (self.k1 + 1.0)) / denominator
        return total

    def search(self, query: str, k: int) -> list[Document]:
        """Return the top ``k`` documents by BM25 score (ties keep order)."""
        scored = [
            (self.score(query, index), index)
            for index in range(len(self.documents))
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.documents[index] for score, index in scored[:k] if score > 0.0]


class HybridRetriever:
    """Reciprocal-rank fusion of a dense retriever and a BM25 index.

    Args:
        dense: A retriever with ``invoke(question)`` returning documents
            (e.g. the Qdrant similarity retriever).
        bm25: BM25 index over the same chunks.
        k: How many documents to return.
        candidates: How many documents each ranker contributes to the fusion.
        rrf_k: RRF constant (60 is the usual default).
    """

    def __init__(
        self,
        dense,
        bm25: BM25Index,
        *,
        k: int = 5,
        candidates: int = 10,
        rrf_k: int = 60,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.k = k
        self.candidates = candidates
        self.rrf_k = rrf_k

    @staticmethod
    def _key(document: Document) -> str:
        """Stable identity for a document in the fusion (prefers ``chunk_id``)."""
        metadata = document.metadata or {}
        return str(metadata.get("chunk_id") or metadata.get("content_hash") or document.page_content)

    def invoke(self, question: str) -> list[Document]:
        """Fuse dense and BM25 rankings and return the top ``k`` documents.

        Args:
            question: The query.

        Returns:
            Up to ``k`` documents, best-fused first.
        """
        dense_docs = self.dense.invoke(question)[: self.candidates]
        sparse_docs = self.bm25.search(question, self.candidates)

        fused: dict[str, float] = {}
        documents: dict[str, Document] = {}
        for rank, doc in enumerate(dense_docs, start=1):
            key = self._key(doc)
            documents.setdefault(key, doc)
            fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, doc in enumerate(sparse_docs, start=1):
            key = self._key(doc)
            documents.setdefault(key, doc)
            fused[key] = fused.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        ordered = sorted(fused.items(), key=lambda item: -item[1])
        return [documents[key] for key, _ in ordered[: self.k]]
