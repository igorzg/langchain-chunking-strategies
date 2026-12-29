"""Unit tests for BM25 and hybrid (RRF) retrieval."""

import pytest
from langchain_core.documents import Document

from chunking_core import BM25Index, HybridRetriever


def make_docs():
    return [
        Document(page_content="Invoices are due fourteen days after issuance.", metadata={"chunk_id": "c1"}),
        Document(page_content="Refunds are issued within five business days.", metadata={"chunk_id": "c2"}),
        Document(page_content="Webhook deliveries are retried up to eight times.", metadata={"chunk_id": "c3"}),
        Document(page_content="The API rate limit is 600 requests per minute.", metadata={"chunk_id": "c4"}),
    ]


def test_bm25_tokenize_drops_stopwords():
    tokens = BM25Index.tokenize("The invoice IS due and it is late")
    assert tokens == ["invoice", "due", "late"]


def test_bm25_ranks_exact_term_first():
    index = BM25Index(make_docs())
    hits = index.search("invoices due", k=2)
    assert hits[0].metadata["chunk_id"] == "c1"


def test_bm25_returns_nothing_for_no_matching_term():
    index = BM25Index(make_docs())
    assert index.search("elephant", k=3) == []


def test_bm25_is_case_insensitive():
    index = BM25Index(make_docs())
    hits = index.search("REFUNDS", k=1)
    assert hits[0].metadata["chunk_id"] == "c2"


def test_bm25_idf_is_positive_and_rare_term_scores_higher():
    docs = make_docs() + [Document(page_content="more invoices text", metadata={"chunk_id": "c5"})]
    index = BM25Index(docs)
    # 'invoices' appears in 2 docs, 'refunds' in 1 -> rare term has higher idf
    assert index.idf("refunds") > index.idf("invoices") > 0.0


def test_bm25_empty_corpus_is_safe():
    index = BM25Index([])
    assert index.search("anything", k=3) == []
    assert index.score("anything", 0) == 0.0


class StubDense:
    """Returns a fixed ranking; a dummy second doc only known to dense."""

    def __init__(self, docs):
        self.docs = docs
        self.called = 0

    def invoke(self, question):
        self.called += 1
        return list(self.docs)


def test_hybrid_fuses_dense_and_bm25_with_rrf():
    docs = make_docs()
    bm25 = BM25Index(docs)
    # Dense prefers c4 first; BM25 prefers c1 first for the query.
    dense = StubDense([docs[3], docs[0]])
    retriever = HybridRetriever(dense, bm25, k=2, candidates=10)
    hits = retriever.invoke("invoices due")

    # Both c4 (dense rank 1) and c1 (bm25 rank 1, dense rank 2) should surface.
    keys = [h.metadata["chunk_id"] for h in hits]
    assert keys[0] in {"c1", "c4"}
    assert "c1" in keys and "c4" in keys


def test_hybrid_items_in_both_lists_rank_higher():
    docs = make_docs()
    bm25 = BM25Index(docs)
    dense = StubDense([docs[0], docs[1]])  # c1 rank1, c2 rank2
    retriever = HybridRetriever(dense, bm25, k=1, candidates=10)
    hits = retriever.invoke("invoices due")
    # c1 is rank 1 in dense and rank 1 in BM25 -> wins the fusion
    assert hits[0].metadata["chunk_id"] == "c1"


def test_hybrid_falls_back_to_page_content_when_no_chunk_id():
    docs = [Document(page_content="alpha beta"), Document(page_content="gamma delta")]
    bm25 = BM25Index(docs)
    dense = StubDense(docs)
    retriever = HybridRetriever(dense, bm25, k=2)
    hits = retriever.invoke("alpha")
    assert len(hits) == 2


def test_hybrid_returns_at_most_k():
    docs = make_docs()
    bm25 = BM25Index(docs)
    dense = StubDense(docs)
    hits = HybridRetriever(dense, bm25, k=2, candidates=10).invoke("invoices refunds webhook")
    assert len(hits) == 2


def test_hybrid_empty_dense_and_no_bm25_match_returns_nothing():
    docs = make_docs()
    bm25 = BM25Index(docs)
    dense = StubDense([])
    assert HybridRetriever(dense, bm25, k=3).invoke("elephant") == []
