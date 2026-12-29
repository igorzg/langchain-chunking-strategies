"""Unit tests for the Corpus loader."""

import json

import pytest

from chunking_core import Corpus


def make_corpus(tmp_path):
    (tmp_path / "handbook.md").write_text("# Title\n\nbody text\n", encoding="utf-8")
    (tmp_path / "billing.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "records.json").write_text('{"a": {"b": 1}}', encoding="utf-8")
    return Corpus(tmp_path)


def test_files_map_covers_all_expected_kinds():
    assert set(Corpus.FILES.values()) == {
        "markdown",
        "python",
        "html",
        "json",
        "prose",
        "longform",
        "pdf",
        "guide",
    }


def test_kinds_property_lists_all_kinds():
    corpus = Corpus()
    assert "markdown" in corpus.kinds
    assert "longform" in corpus.kinds
    assert len(corpus.kinds) == len(Corpus.FILES)


def test_load_reads_documents_with_metadata(tmp_path):
    corpus = make_corpus(tmp_path)
    documents = corpus.load()
    by_source = {doc.metadata["source"]: doc for doc in documents}
    assert set(by_source) == {"handbook.md", "billing.py", "records.json"}
    assert by_source["handbook.md"].metadata["kind"] == "markdown"
    assert by_source["billing.py"].metadata["kind"] == "python"
    assert "body text" in by_source["handbook.md"].page_content


def test_load_filters_by_kind(tmp_path):
    corpus = make_corpus(tmp_path)
    documents = corpus.load(kinds=["markdown"])
    assert len(documents) == 1
    assert documents[0].metadata["kind"] == "markdown"


def test_load_skips_files_that_do_not_exist(tmp_path):
    (tmp_path / "handbook.md").write_text("only one file\n", encoding="utf-8")
    documents = Corpus(tmp_path).load()
    assert len(documents) == 1
    assert documents[0].metadata["source"] == "handbook.md"


def test_load_json_parses_file(tmp_path):
    corpus = make_corpus(tmp_path)
    assert corpus.load_json() == {"a": {"b": 1}}


def test_resolve_directory_uses_explicit_directory(tmp_path):
    corpus = Corpus(tmp_path)
    assert corpus.resolve_directory() == tmp_path.resolve()


def test_resolve_directory_uses_environment_override(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNKING_CORPUS_DIR", str(tmp_path))
    assert Corpus().resolve_directory() == tmp_path.resolve()


def test_load_json_rejects_invalid_json(tmp_path):
    (tmp_path / "records.json").write_text("not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        Corpus(tmp_path).load_json()
