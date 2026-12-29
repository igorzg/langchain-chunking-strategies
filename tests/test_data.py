"""Integrity checks for the evaluation dataset."""

import json
from collections import Counter
from pathlib import Path

from chunking_core import Corpus, Evaluator

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "data" / "eval" / "queries.json"
CORPUS_DIR = ROOT / "data" / "corpus"

ALLOWED_TYPES = {
    "single-hop",
    "multi-hop",
    "pronoun",
    "table",
    "ambiguous",
    "negation",
    "cross-boundary",
}


def load_queries():
    return json.loads(QUERIES.read_text(encoding="utf-8"))


def test_queries_file_exists():
    assert QUERIES.is_file()


def test_dataset_shape_and_fields():
    queries = load_queries()
    assert len(queries) == 73
    for entry in queries:
        assert entry["question"].strip()
        assert isinstance(entry["passages"], list) and entry["passages"]
        assert all(isinstance(p, str) and p.strip() for p in entry["passages"])
        assert entry["kind"] in set(Corpus.FILES.values())
        assert entry["type"] in ALLOWED_TYPES
        assert entry["split"] in {"dev", "test"}


def test_questions_are_unique():
    questions = [q["question"] for q in load_queries()]
    assert len(questions) == len(set(questions))


def test_all_kinds_are_covered():
    assert {q["kind"] for q in load_queries()} == set(Corpus.FILES.values())


def test_both_splits_are_populated():
    counts = Counter(q["split"] for q in load_queries())
    assert counts["dev"] > 0
    assert counts["test"] > 0
    assert counts["dev"] + counts["test"] == 73


def test_multiple_question_types_are_covered():
    types = {q["type"] for q in load_queries()}
    # The hard cases that make NDCG / passage recall meaningful.
    assert {"multi-hop", "negation", "pronoun", "table"} <= types


def test_there_are_multi_passage_questions():
    multi = [q for q in load_queries() if len(q["passages"]) > 1]
    assert multi, "expected at least one question with several evidence passages"


def test_every_passage_appears_in_its_corpus_document():
    by_kind = {
        doc.metadata["kind"]: Evaluator.normalize(doc.page_content)
        for doc in Corpus(CORPUS_DIR).load()
    }
    for entry in load_queries():
        haystack = by_kind[entry["kind"]]
        for passage in entry["passages"]:
            assert Evaluator.normalize(passage) in haystack, (
                f"passage not found in {entry['kind']} corpus: {passage!r}"
            )
