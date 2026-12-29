"""Unit tests for Evaluator case loading, filtering and path resolution."""

import json

import pytest

from chunking_core import Evaluator, EvaluationCase


def write_cases(tmp_path, entries):
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_case_defaults():
    case = EvaluationCase(question="q", passages=("p",))
    assert case.kind == ""
    assert case.type == "single-hop"
    assert case.split == "dev"


def test_load_accepts_singular_and_plural_passages(tmp_path):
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
    )
    cases = Evaluator(path=path).load()

    assert len(cases) == 2
    assert cases[0].passages == ("p1",)
    assert cases[0].split == "dev"
    assert cases[1].passages == ("a", "b")
    assert cases[1].type == "multi-hop"
    assert cases[1].split == "test"


def test_load_filters_by_kind(tmp_path):
    path = write_cases(
        tmp_path,
        [
            {"question": "q1", "passages": ["p"], "kind": "markdown"},
            {"question": "q2", "passages": ["p"], "kind": "python"},
        ],
    )
    cases = Evaluator(path=path).load(kinds=["python"])
    assert [c.question for c in cases] == ["q2"]


def test_load_filters_by_split(tmp_path):
    path = write_cases(
        tmp_path,
        [
            {"question": "q1", "passages": ["p"], "kind": "markdown", "split": "dev"},
            {"question": "q2", "passages": ["p"], "kind": "markdown", "split": "test"},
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
    # resolve_path only computes the path; existence is checked when it is read.
    assert Evaluator().resolve_path() == missing.resolve()
    with pytest.raises(FileNotFoundError):
        Evaluator().load()
