"""Unit tests for Evaluator case loading via the benchmark dataset."""

import json

from chunking_core import BenchmarkDataset, EvaluationCase, Evaluator, RelevantPassage


def make_dataset(tmp_path, entries, *, manifest_kinds=None):
    (tmp_path / "documents").mkdir(parents=True, exist_ok=True)
    (tmp_path / "documents" / "doc.md").write_text("alpha beta gamma\n", encoding="utf-8")
    if manifest_kinds is not None:
        (tmp_path / "manifest.json").write_text(
            json.dumps({"name": "t", "version": "1.0.0", "kinds": manifest_kinds}),
            encoding="utf-8",
        )
    (tmp_path / "queries.json").write_text(
        json.dumps({"schema": "chunking-eval", "version": "1.0.0", "queries": entries}),
        encoding="utf-8",
    )
    return BenchmarkDataset(tmp_path)


def test_case_defaults():
    case = EvaluationCase(question="q", passages=(RelevantPassage("p"),))
    assert case.kind == ""
    assert case.category == ""
    assert case.difficulty == ""
    assert case.split == "dev"


def test_load_accepts_legacy_singular_and_plural_passages(tmp_path):
    dataset = make_dataset(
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
    cases = Evaluator(dataset=dataset).load()

    assert len(cases) == 2
    assert [p.text for p in cases[0].passages] == ["p1"]
    assert all(p.grade == 2 for p in cases[0].passages)  # legacy default grade
    assert cases[0].split == "dev"
    assert [p.text for p in cases[1].passages] == ["a", "b"]
    assert cases[1].category == "multi-hop"  # category falls back to "type"
    assert cases[1].split == "test"


def test_load_current_schema_with_grades_and_metadata(tmp_path):
    dataset = make_dataset(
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
        manifest_kinds={"doc.md": "markdown"},
    )
    cases = Evaluator(dataset=dataset).load()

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
    dataset = make_dataset(
        tmp_path,
        [
            {"question": "q1", "relevant_passages": [{"text": "p"}], "kind": "markdown"},
            {"question": "q2", "relevant_passages": [{"text": "p"}], "kind": "python"},
        ],
    )
    cases = Evaluator(dataset=dataset).load(kinds=["python"])
    assert [c.question for c in cases] == ["q2"]


def test_load_filters_by_split(tmp_path):
    dataset = make_dataset(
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
    evaluator = Evaluator(dataset=dataset)
    assert [c.question for c in evaluator.load(split="test")] == ["q2"]
    assert len(evaluator.load(split="dev")) == 1
    assert len(evaluator.load()) == 2


def test_evaluator_uses_default_dataset():
    evaluator = Evaluator()
    assert evaluator.dataset.metadata().name == "demo"
    assert len(evaluator.load(split="test")) > 0
