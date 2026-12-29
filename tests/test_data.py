"""Integrity checks for the versioned evaluation dataset."""

from collections import Counter
from pathlib import Path

from chunking_core import Corpus, Evaluator
from chunking_core.configfile import ConfigFile

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "datasets" / "demo" / "queries.yaml"
CORPUS_DIR = ROOT / "datasets" / "demo" / "documents"

ALLOWED_DIFFICULTY = {"easy", "medium", "hard"}
ALLOWED_SPLITS = {"train", "dev", "test"}


def load_dataset():
    return ConfigFile.read(QUERIES)


def corpus_kinds():
    from chunking_core import BenchmarkDataset

    return set(BenchmarkDataset(QUERIES.parent).metadata().kinds.values())


def test_dataset_is_versioned_and_named():
    dataset = load_dataset()
    assert dataset["schema"] == "chunking-eval"
    assert dataset["version"] == "2.5.0"
    assert dataset["name"]
    assert "provenance" in dataset


def test_dataset_shape_and_fields():
    queries = load_dataset()["queries"]
    assert len(queries) == 134
    for entry in queries:
        assert entry["query_id"].strip()
        assert entry["question"].strip()
        assert entry["kind"] in corpus_kinds()
        assert entry["document_type"]
        assert entry["difficulty"] in ALLOWED_DIFFICULTY
        assert entry["category"]
        assert entry["split"] in ALLOWED_SPLITS
        passages = entry["relevant_passages"]
        assert isinstance(passages, list) and passages
        for passage in passages:
            assert passage["text"].strip()
            assert isinstance(passage["grade"], int) and passage["grade"] > 0
        assert entry["answer_sources"]
        assert entry["source_document_ids"]
        assert len(entry["relevant_passage_ids"]) == len(passages)
        assert [p["id"] for p in passages] == entry["relevant_passage_ids"]
        for passage in passages:
            assert passage["id"]


def test_query_ids_are_unique():
    ids = [q["query_id"] for q in load_dataset()["queries"]]
    assert len(ids) == len(set(ids))


def test_questions_are_unique():
    questions = [q["question"] for q in load_dataset()["queries"]]
    assert len(questions) == len(set(questions))


def test_all_kinds_are_covered():
    assert {q["kind"] for q in load_dataset()["queries"]} == corpus_kinds()


def test_splits_are_populated():
    counts = Counter(q["split"] for q in load_dataset()["queries"])
    assert counts["train"] > 0
    assert counts["dev"] > 0
    assert counts["test"] > 0
    assert counts["train"] + counts["dev"] + counts["test"] == 134


def test_categories_and_difficulties_are_covered():
    queries = load_dataset()["queries"]
    categories = {q["category"] for q in queries}
    difficulties = {q["difficulty"] for q in queries}
    assert {
        "multi-hop", "tabular", "negation", "coreference",
        "code", "long-document", "hierarchical", "across-documents",
    } <= categories
    assert {"easy", "hard"} <= difficulties


def test_graded_relevance_is_present():
    graded = [
        q
        for q in load_dataset()["queries"]
        if len({p["grade"] for p in q["relevant_passages"]}) > 1
    ]
    assert graded, "expected at least one question with graded (multi-level) relevance"


def test_every_passage_appears_in_a_corpus_document():
    from chunking_core import BenchmarkDataset

    by_kind = {
        doc.metadata["kind"]: Evaluator.normalize(doc.page_content)
        for doc in Corpus(BenchmarkDataset(QUERIES.parent)).load()
    }
    for entry in load_dataset()["queries"]:
        for passage in entry["relevant_passages"]:
            found = any(
                Evaluator.normalize(passage["text"]) in text for text in by_kind.values()
            )
            assert found, f"passage not found in any corpus document: {passage['text']!r}"


def test_cross_document_queries_have_multiple_sources():
    entries = [q for q in load_dataset()["queries"] if q["category"] == "across-documents"]
    assert entries
    for entry in entries:
        assert len(entry["answer_sources"]) >= 2
        assert len(entry["relevant_passages"]) >= 2
