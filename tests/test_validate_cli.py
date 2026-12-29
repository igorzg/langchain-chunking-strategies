"""Offline tests for the chunking-validate CLI."""

import json

from benchmark.validate import ValidateCli


def write_report(tmp_path):
    report = {
        "details": {
            "01 Fixed character": [
                {"query_id": "q1", "faithfulness": 5, "completeness": 4, "relevance": 4},
                {"query_id": "q2", "faithfulness": 3, "completeness": 2, "relevance": 5},
            ]
        }
    }
    path = tmp_path / "rag-llm.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def write_labels(tmp_path):
    labels = {
        "grades": {"q1": {"q1-p1": 3}},
        "verdicts": {
            "q1": {"faithfulness": 5, "completeness": 4, "relevance": 4},
            "q2": {"faithfulness": 4, "completeness": 3, "relevance": 5},
        },
    }
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels), encoding="utf-8")
    return path


def test_agreement_report_prints_table(tmp_path, capsys):
    report = write_report(tmp_path)
    labels = write_labels(tmp_path)
    ValidateCli._report_agreement(str(report), __import__("chunking_core").AnnotationStore(labels))
    out = capsys.readouterr().out
    assert "Judge vs human agreement" in out
    assert "faithfulness" in out and "completeness" in out and "relevance" in out
    assert "0.500" in out  # MAE 0.5 for faithfulness (0 + 1 over 2)


def test_agreement_report_without_labels(tmp_path, capsys):
    report = write_report(tmp_path)
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    ValidateCli._report_agreement(str(report), __import__("chunking_core").AnnotationStore(empty))
    assert "no human verdicts" in capsys.readouterr().out


def test_apply_grades_writes_dataset(tmp_path, capsys):
    dataset = {
        "schema": "chunking-eval", "version": "x",
        "queries": [{"query_id": "q1", "relevant_passages": [{"id": "q1-p1", "text": "t", "grade": 3}]}],
    }
    dpath = tmp_path / "queries.json"
    dpath.write_text(json.dumps(dataset), encoding="utf-8")
    labels = write_labels(tmp_path)
    out = tmp_path / "annotated.json"

    ValidateCli._apply(str(dpath), __import__("chunking_core").AnnotationStore(labels), str(out))
    assert out.is_file()
    updated = json.loads(out.read_text())
    assert updated["queries"][0]["relevant_passages"][0]["grade"] == 3
    assert "human grades applied" in capsys.readouterr().out


def test_cli_defaults():
    args = ValidateCli()._parser.parse_args(["--labels", "x.json"])
    assert args.labels == "x.json"
    assert args.rag_report is None
    assert args.apply_grades is False
    assert args.dataset == "data/eval/queries.json"


def test_write_draft_mode_does_not_require_labels(tmp_path, capsys):
    dataset = {"queries": [{"query_id": "q1", "relevant_passages": [{"id": "q1-p1", "text": "t", "grade": 3}]}]}
    dpath = tmp_path / "queries.json"
    dpath.write_text(json.dumps(dataset), encoding="utf-8")
    out = tmp_path / "draft.json"

    import sys
    from benchmark.validate import ValidateCli

    old = sys.argv
    try:
        sys.argv = ["chunking-validate", "--write-draft", str(out), "--dataset", str(dpath)]
        ValidateCli().run()
    finally:
        sys.argv = old
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["source"] == "model-drafted"
    assert "NOT human labels" in capsys.readouterr().out


def test_agreement_warns_on_model_drafted_labels(tmp_path, capsys):
    report = write_report(tmp_path)
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps({
        "source": "model-drafted",
        "grades": {},
        "verdicts": {"q1": {"faithfulness": 5, "completeness": 4, "relevance": 4}},
    }), encoding="utf-8")
    from chunking_core import AnnotationStore

    ValidateCli._report_agreement(str(report), AnnotationStore(draft))
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "model-drafted" in out
