"""Unit tests for Evaluator case loading, filtering and path resolution."""

import json

import pytest

from chunking_core import Evaluator, EvaluationCase, RelevantPassage


def write_cases(tmp_path, entries, wrap=True):
    path = tmp_path / "queries.json"
    if wrap:
        payload = {"schema": "chunking-eval", "version": "2.0.0", "queries": entries}
    else:
        payload = entries
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_case_defaults():
    case = EvaluationCase(question="q", passages=(RelevantPassage("p"),))
    assert case.kind == ""
    assert case.category == ""
    assert case.difficulty == ""
    assert case.split == "dev"


def test_load_accepts_legacy_singular_and_plural_passages(tmp_path):
    # Legacy flat-list schema: "passage" and "passages" strings, no grades.
    path = write_cases(
        tmp_path,
        [
            {"question": "q1", "passage": "p1", "kind": "markdown"},
            {
                "question": "q2",
                "passages": ["a", "b"],
                "kind": "python",
                "type": "multi-hop",
                "split": "test",
            },
        ],
        wrap=False,
    )
    cases = Evaluator(path=path).load()

    assert len(cases) == 2
    assert [p.text for p in cases[0].passages] == ["p1"]
    assert all(p.grade == 2 for p in cases[0].passages)  # legacy default grade
    assert cases[0].split == "dev"
    assert [p.text for p in cases[1].passages] == ["a", "b"]
    assert cases[1].category == "multi-hop"  # category falls back to "type"
    assert cases[1].split == "test"


def test_load_current_schema_with_grades_and_metadata(tmp_path):
    path = write_cases(
        tmp_path,
        [
            {
                "query_id": "md-dev-001",
                "question": "When are invoices due?",
                "kind": "markdown",
                "document_type": "markdown",
                "difficulty": "easy",
                "category": "factual",
                "split": "dev",
                "relevant_passages": [
                    {"text": "due fourteen days after issuance", "grade": 3}
                ],
                "expected_answer": "fourteen days",
                "answer_sources": ["handbook.md"],
            }
        ],
    )
    cases = Evaluator(path=path).load()

    assert len(cases) == 1
    case = cases[0]
    assert case.query_id == "md-dev-001"
    assert case.kind == "markdown"
    assert case.difficulty == "easy"
    assert case.category == "factual"
    assert case.expected_answer == "fourteen days"
    assert case.answer_sources == ("handbook.md",)
    assert case.passages[0].text == "due fourteen days after issuance"
    assert case.passages[0].grade == 3


def test_load_filters_by_kind(tmp_path):
    path = write_cases(
        tmp_path,
        [
            {"question": "q1", "relevant_passages": [{"text": "p"}], "kind": "markdown"},
            {"question": "q2", "relevant_passages": [{"text": "p"}], "kind": "python"},
        ],
    )
    cases = Evaluator(path=path).load(kinds=["python"])
    assert [c.question for c in cases] == ["q2"]


def test_load_filters_by_split(tmp_path):
    path = write_cases(
        tmp_path,
        [
            {
                "question": "q1",
                "relevant_passages": [{"text": "p"}],
                "kind": "markdown",
                "split": "dev",
            },
            {
                "question": "q2",
                "relevant_passages": [{"text": "p"}],
                "kind": "markdown",
                "split": "test",
            },
        ],
    )
    assert [c.question for c in Evaluator(path=path).load(split="test")] == ["q2"]
    assert len(Evaluator(path=path).load(split="dev")) == 1
    assert len(Evaluator(path=path).load()) == 2


def test_resolve_path_honours_explicit_path(tmp_path):
    path = write_cases(tmp_path, [])
    assert Evaluator(path=path).resolve_path() == path.resolve()


def test_resolve_path_honours_environment(tmp_path, monkeypatch):
    path = write_cases(tmp_path, [])
    monkeypatch.setenv("CHUNKING_EVAL_FILE", str(path))
    assert Evaluator().resolve_path() == path.resolve()


def test_resolve_path_returns_override_without_checking_existence(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    monkeypatch.setenv("CHUNKING_EVAL_FILE", str(missing))
    assert Evaluator().resolve_path() == missing.resolve()
    with pytest.raises(FileNotFoundError):
        Evaluator().load()
