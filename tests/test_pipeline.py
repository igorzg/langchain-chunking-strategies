"""Unit tests for RetrievalPipeline."""

from langchain_core.documents import Document

from chunking_core import Evaluator, EvaluationCase, RelevantPassage, RetrievalPipeline


class FakeEmbeddingsProvider:
    def embeddings(self):
        return "fake-embeddings"


class FakeRetriever:
    def invoke(self, question):
        return []


class FakeStore:
    def __init__(self):
        self.added = None
        self.retriever_k = None

    def add(self, chunks):
        self.added = chunks

    def retriever(self, k):
        self.retriever_k = k
        return FakeRetriever()


class RecordingEvaluator(Evaluator):
    def __init__(self, cases):
        super().__init__()
        self.cases = cases
        self.load_args = None
        self.score_args = None

    def load(self, kinds=None, split=None):
        self.load_args = (kinds, split)
        return self.cases

    def score(self, retriever, cases, k=5):
        self.score_args = (retriever, cases, k)
        return "METRICS"


def make_pipeline(cases):
    store = FakeStore()
    evaluator = RecordingEvaluator(cases)
    pipeline = RetrievalPipeline(
        embeddings=FakeEmbeddingsProvider(), store=store, evaluator=evaluator
    )
    return pipeline, store, evaluator


def make_case(question="q", passage="p", kind="markdown"):
    return EvaluationCase(
        query_id=question, question=question, passages=(RelevantPassage(passage),), kind=kind
    )


def test_index_passes_chunks_to_store():
    pipeline, store, _ = make_pipeline([])
    chunks = [Document(page_content="a"), Document(page_content="b")]
    pipeline.index(chunks)
    assert store.added == chunks


def test_score_returns_none_when_no_cases_match():
    pipeline, store, evaluator = make_pipeline([])
    assert pipeline.score(kinds=["markdown"], split="test", k=5) is None
    assert evaluator.score_args is None


def test_score_forwards_kinds_split_and_k():
    cases = [make_case()]
    pipeline, store, evaluator = make_pipeline(cases)

    result = pipeline.score(kinds=["markdown"], split="test", k=7)

    assert result == "METRICS"
    assert evaluator.load_args == (["markdown"], "test")
    assert store.retriever_k == 7
    retriever, passed_cases, k = evaluator.score_args
    assert isinstance(retriever, FakeRetriever)
    assert passed_cases == cases
    assert k == 7


def test_score_default_arguments():
    cases = [make_case()]
    pipeline, store, evaluator = make_pipeline(cases)

    pipeline.score()

    assert evaluator.load_args == (None, None)
    assert store.retriever_k == 5
