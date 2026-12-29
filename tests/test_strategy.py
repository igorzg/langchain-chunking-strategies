"""Unit tests for the ChunkingStrategy base class."""

import pytest
from langchain_core.documents import Document

from chunking_core import ChunkingStrategy, Settings


def make_dataset(tmp_path):
    """Create a tiny benchmark dataset directory and return its path."""
    import json

    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "handbook.md").write_text("# Heading\n\nsome markdown body\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"name": "t", "version": "1.0.0", "kinds": {"handbook.md": "markdown"}}),
        encoding="utf-8",
    )
    (tmp_path / "queries.json").write_text(
        json.dumps({"schema": "chunking-eval", "version": "1.0.0", "queries": []}),
        encoding="utf-8",
    )
    return tmp_path


class DummyStrategy(ChunkingStrategy):
    name = "dummy-strategy"
    title = "Dummy strategy"
    description = "dummy description"
    default_chunk_size = 123
    default_overlap = 45
    default_kinds = ("markdown",)

    def __init__(self, settings=None):
        super().__init__(settings)
        self.seen_documents = None

    def configure(self, parser):
        parser.add_argument("--threshold", type=float, default=90.0)

    def split(self, documents):
        self.seen_documents = documents
        return [
            Document(
                page_content="chunk",
                metadata={"source": doc.metadata["source"], "kind": doc.metadata.get("kind")},
            )
            for doc in documents
        ]


class FakeReporter:
    def __init__(self):
        self.chunk_calls = []
        self.metric_calls = []

    def print_chunks(self, title, chunks, show=3):
        self.chunk_calls.append((title, len(chunks)))

    def print_metrics(self, strategy, indexed, metrics, k):
        self.metric_calls.append((strategy, indexed, metrics, k))


def test_cannot_instantiate_abstract_base():
    with pytest.raises(TypeError):
        ChunkingStrategy()  # type: ignore[abstract]


def test_class_defaults_are_applied_to_settings():
    strategy = DummyStrategy(Settings())
    assert strategy.settings.chunk_size == 123
    assert strategy.settings.overlap == 45


def test_explicit_settings_are_not_overwritten():
    strategy = DummyStrategy(Settings(chunk_size=7, overlap=2))
    assert strategy.settings.chunk_size == 7
    assert strategy.settings.overlap == 2


def test_build_parser_exposes_shared_and_custom_options():
    strategy = DummyStrategy(Settings())
    parser = strategy.build_parser()
    assert parser.parser.prog == "dummy-strategy"

    parsed = parser.parse(["--threshold", "77"])
    assert parsed.extras["threshold"] == 77.0
    assert parsed.chunk_size == 123
    assert parsed.kinds == ["markdown"]


def test_chunk_loads_corpus_and_splits(tmp_path):
    dataset_dir = make_dataset(tmp_path)
    strategy = DummyStrategy(Settings(dataset=str(dataset_dir), kinds=["markdown"]))
    chunks = strategy.chunk()
    assert len(chunks) == 1
    assert strategy.seen_documents is not None and len(strategy.seen_documents) == 1
    assert strategy.seen_documents[0].metadata["kind"] == "markdown"


def test_chunk_enriches_with_integrity_metadata(tmp_path):
    dataset_dir = make_dataset(tmp_path)
    strategy = DummyStrategy(Settings(dataset=str(dataset_dir), kinds=["markdown"]))
    chunks = strategy.chunk()

    metadata = chunks[0].metadata
    assert metadata["doc_id"] == "handbook.md"
    assert metadata["chunk_id"].startswith("handbook.md:00000:")
    assert metadata["chunk_index"] == 0
    assert metadata["parent_id"] is None
    assert metadata["strategy"] == "dummy-strategy"
    assert metadata["config"] == {"chunk_size": 123, "overlap": 45}
    assert len(metadata["content_hash"]) == 64
    assert metadata["token_count"] > 0
    # "chunk" is not a substring of the real corpus, so offsets are honest -1.
    assert metadata["start_char"] == -1
    assert metadata["end_char"] == -1


def test_chunking_config_merges_extras():
    strategy = DummyStrategy(Settings())
    strategy.settings.extras = {"threshold": 90.0}
    assert strategy.chunking_config() == {"chunk_size": 123, "overlap": 45, "threshold": 90.0}


def test_describe_default_is_noop(capsys):
    strategy = DummyStrategy(Settings())
    strategy.describe([])
    assert capsys.readouterr().out == ""


def test_run_chunk_mode_reports_without_indexing(tmp_path):
    dataset_dir = make_dataset(tmp_path)
    strategy = DummyStrategy(Settings(dataset=str(dataset_dir), kinds=["markdown"]))
    strategy.reporter = FakeReporter()

    called = {"index": False}
    strategy.index_and_score = lambda chunks: called.__setitem__("index", True)

    strategy.run()

    assert called["index"] is False
    assert strategy.reporter.chunk_calls == [("Dummy strategy", 1)]


def test_run_index_mode_calls_index_and_score(tmp_path):
    dataset_dir = make_dataset(tmp_path)
    strategy = DummyStrategy(
        Settings(dataset=str(dataset_dir), kinds=["markdown"], mode="index")
    )
    strategy.reporter = FakeReporter()

    received = []
    strategy.index_and_score = lambda chunks: received.append(chunks)

    strategy.run()

    assert len(received) == 1
    assert len(received[0]) == 1


def test_run_from_cli_updates_settings(tmp_path):
    dataset_dir = make_dataset(tmp_path)
    strategy = DummyStrategy()
    strategy.reporter = FakeReporter()

    strategy.run_from_cli(
        ["--chunk-size", "50", "--dataset", str(dataset_dir), "--kinds", "markdown"]
    )

    assert strategy.settings.chunk_size == 50
    assert strategy.settings.mode == "chunk"
    assert strategy.reporter.chunk_calls == [("Dummy strategy", 1)]


def test_cleanup_benchmark_is_safe_without_store():
    strategy = DummyStrategy(Settings())
    strategy.cleanup_benchmark()  # must not raise


class FakeBenchStore:
    def __init__(self):
        self.k = None
        self.dropped = False

    def retriever(self, k):
        self.k = k
        return "benchmark-retriever"

    def drop(self):
        self.dropped = True


class FakeBenchPipeline:
    def __init__(self):
        self.store = FakeBenchStore()
        self.indexed = None

    def index(self, chunks):
        self.indexed = chunks


def test_benchmark_retriever_and_cleanup(tmp_path):
    dataset_dir = make_dataset(tmp_path)
    strategy = DummyStrategy(Settings(dataset=str(dataset_dir), kinds=["markdown"]))
    pipeline = FakeBenchPipeline()
    strategy.build_pipeline = lambda: pipeline

    retriever, note = strategy.benchmark_retriever(4)

    assert retriever == "benchmark-retriever"
    assert note == ""
    assert pipeline.store.k == 4
    assert pipeline.indexed is not None and len(pipeline.indexed) == 1

    strategy.cleanup_benchmark()
    assert pipeline.store.dropped is True
    assert strategy._benchmark_store is None
