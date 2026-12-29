"""Unit tests for the Corpus facade over a benchmark dataset."""

import pytest

from chunking_core import BenchmarkDataset, Corpus


def make_dataset(tmp_path):
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "handbook.md").write_text("# Title\n\nbody text\n", encoding="utf-8")
    (documents / "billing.py").write_text("VALUE = 1\n", encoding="utf-8")
    (documents / "records.json").write_text('{"a": {"b": 1}}', encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        '{"name": "temp", "version": "1.0.0", "kinds": {'
        '"handbook.md": "markdown", "billing.py": "python", "records.json": "json"}}',
        encoding="utf-8",
    )
    (tmp_path / "queries.json").write_text(
        '{"schema": "chunking-eval", "version": "1.0.0", "queries": []}', encoding="utf-8"
    )
    return BenchmarkDataset(tmp_path)


def make_corpus(tmp_path):
    return Corpus(make_dataset(tmp_path))


def test_load_reads_documents_with_metadata(tmp_path):
    corpus = make_corpus(tmp_path)
    documents = corpus.load()
    by_source = {doc.metadata["source"]: doc for doc in documents}
    assert set(by_source) == {"handbook.md", "billing.py", "records.json"}
    assert by_source["handbook.md"].metadata["kind"] == "markdown"
    assert by_source["billing.py"].metadata["kind"] == "python"
    assert "body text" in by_source["handbook.md"].page_content


def test_load_filters_by_kind(tmp_path):
    documents = make_corpus(tmp_path).load(kinds=["markdown"])
    assert len(documents) == 1
    assert documents[0].metadata["kind"] == "markdown"


def test_load_json_parses_file(tmp_path):
    assert make_corpus(tmp_path).load_json() == {"a": {"b": 1}}


def test_load_json_rejects_invalid_json(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "records.json").write_text("not json", encoding="utf-8")
    with pytest.raises(Exception):
        make_corpus(tmp_path).load_json()


def test_documents_without_kind_map_fall_back_to_suffix(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "queries.json").write_text('{"queries": []}', encoding="utf-8")
    dataset = BenchmarkDataset(tmp_path)
    documents = Corpus(dataset).load()
    assert [d.metadata["kind"] for d in documents] == ["text"]


def test_corpus_defaults_to_default_dataset():
    corpus = Corpus()
    assert corpus.dataset.metadata().name == "demo"
    assert len(corpus.load()) == 8
