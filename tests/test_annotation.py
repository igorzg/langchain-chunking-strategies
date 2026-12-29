"""Unit tests for human annotation, grade application and judge validation."""

import json

import pytest

from chunking_core import (
    Agreement,
    AnnotationStore,
    JudgeAgreement,
    RelevanceApplier,
    llm_verdicts_from_report,
)


def test_annotation_store_roundtrip(tmp_path):
    path = tmp_path / "labels.json"
    store = AnnotationStore(path)
    store.set_grade("q1", "p1", 3)
    store.set_grade("q1", "p2", 1)
    store.set_verdict("q1", "faithfulness", 5)
    store.set_verdict("q1", "completeness", 4)
    store.save()

    reloaded = AnnotationStore(path)
    assert reloaded.grades == {"q1": {"p1": 3, "p2": 1}}
    assert reloaded.verdicts == {"q1": {"faithfulness": 5, "completeness": 4}}


def test_annotation_store_rejects_out_of_range():
    store = AnnotationStore("/nonexistent/labels.json")
    with pytest.raises(ValueError):
        store.set_grade("q", "p", 4)
    with pytest.raises(ValueError):
        store.set_grade("q", "p", -1)
    with pytest.raises(ValueError):
        store.set_verdict("q", "bogus", 3)
    with pytest.raises(ValueError):
        store.set_verdict("q", "faithfulness", 6)


def test_relevance_applier_replaces_only_annotated_grades(tmp_path):
    dataset = {
        "schema": "chunking-eval",
        "version": "test",
        "queries": [
            {
                "query_id": "q1",
                "relevant_passages": [
                    {"id": "q1-p1", "text": "a", "grade": 3},
                    {"id": "q1-p2", "text": "b", "grade": 2},
                ],
            },
            {
                "query_id": "q2",
                "relevant_passages": [{"id": "q2-p1", "text": "c", "grade": 3}],
            },
        ],
    }
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    store = AnnotationStore(tmp_path / "labels.json")
    store.set_grade("q1", "q1-p1", 1)  # human disagrees with the seed

    updated, counts = RelevanceApplier.apply(path, store)
    assert counts == {"total": 3, "graded": 1, "queries": 1}
    assert updated["queries"][0]["relevant_passages"][0]["grade"] == 1
    assert updated["queries"][0]["relevant_passages"][1]["grade"] == 2  # untouched
    assert updated["queries"][1]["relevant_passages"][0]["grade"] == 3  # untouched
    assert "human" in updated["provenance"].lower()
    assert "1 of 3" in updated["provenance"]


def test_relevance_applier_with_no_annotations_keeps_provenance(tmp_path):
    dataset = {"provenance": "seeded", "queries": [
        {"query_id": "q1", "relevant_passages": [{"id": "p", "text": "x", "grade": 3}]}
    ]}
    path = tmp_path / "q.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    updated, counts = RelevanceApplier.apply(path, AnnotationStore(tmp_path / "none.json"))
    assert counts["graded"] == 0
    assert updated["provenance"] == "seeded"


def test_judge_agreement_computes_mae_exact_and_pearson():
    llm = {
        "q1": {"faithfulness": 5, "completeness": 3, "relevance": 4},
        "q2": {"faithfulness": 3, "completeness": 4, "relevance": 4},
        "q3": {"faithfulness": 1, "completeness": 2, "relevance": 5},
    }
    human = {
        "q1": {"faithfulness": 5, "completeness": 4, "relevance": 4},
        "q2": {"faithfulness": 4, "completeness": 4, "relevance": 3},
        "q3": {"faithfulness": 2, "completeness": 1, "relevance": 5},
    }
    by_dim = {a.dimension: a for a in JudgeAgreement.compare(llm, human)}
    faith = by_dim["faithfulness"]
    assert faith.n == 3
    assert faith.mae == pytest.approx(2 / 3)  # |0| + |1| + |1| over 3
    assert faith.exact == pytest.approx(1 / 3)
    assert faith.pearson is not None and faith.pearson > 0.8
    assert by_dim["completeness"].exact == pytest.approx(1 / 3)
    assert by_dim["relevance"].mae == pytest.approx(1 / 3)


def test_judge_agreement_no_overlap_returns_zero_n():
    llm = {"q1": {"faithfulness": 5, "completeness": 5, "relevance": 5}}
    human = {"q2": {"faithfulness": 5, "completeness": 5, "relevance": 5}}
    result = JudgeAgreement.compare(llm, human)
    assert all(a.n == 0 for a in result)


def test_judge_agreement_pearson_none_without_variance():
    same = {"q1": {"faithfulness": 4, "completeness": 4, "relevance": 4},
            "q2": {"faithfulness": 4, "completeness": 4, "relevance": 4}}
    result = {a.dimension: a for a in JudgeAgreement.compare(same, same)}
    assert result["faithfulness"].pearson is None
    assert result["faithfulness"].exact == 1.0


def test_llm_verdicts_from_report_reads_details(tmp_path):
    report = {
        "details": {
            "01 Fixed character": [
                {"query_id": "q1", "faithfulness": 5, "completeness": 4, "relevance": 4},
                {"query_id": "q2", "error": "invalid JSON verdict"},
            ]
        }
    }
    path = tmp_path / "rag-llm.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    verdicts = llm_verdicts_from_report(path)
    assert verdicts == {"q1": {"faithfulness": 5, "completeness": 4, "relevance": 4}}


def test_agreement_dataclass_fields():
    agreement = Agreement(dimension="mrr", n=2, mae=0.5, exact=0.5, pearson=None)
    assert agreement.dimension == "mrr"
    assert agreement.pearson is None


def test_label_drafts_builds_from_dataset_and_report(tmp_path):
    from chunking_core import LabelDrafts

    dataset = {
        "queries": [
            {
                "query_id": "q1",
                "relevant_passages": [
                    {"id": "q1-p1", "text": "a", "grade": 3},
                    {"id": "q1-p2", "text": "b", "grade": 2},
                ],
            }
        ]
    }
    dpath = tmp_path / "queries.json"
    dpath.write_text(json.dumps(dataset), encoding="utf-8")
    report = {
        "details": {
            "01 Fixed character": [
                {"query_id": "q1", "faithfulness": 4, "completeness": 3, "relevance": 5}
            ]
        }
    }
    rpath = tmp_path / "rag.json"
    rpath.write_text(json.dumps(report), encoding="utf-8")

    payload = LabelDrafts.build(dpath, rpath, created_at="2026-01-01T00:00:00Z")
    assert payload["source"] == "model-drafted"
    assert "NOT human labels" in payload["note"]
    assert payload["grades"] == {"q1": {"q1-p1": 3, "q1-p2": 2}}
    assert payload["verdicts"] == {"q1": {"faithfulness": 4, "completeness": 3, "relevance": 5}}
    assert payload["created_at"] == "2026-01-01T00:00:00Z"


def test_label_drafts_without_report_has_no_verdicts(tmp_path):
    from chunking_core import LabelDrafts

    dpath = tmp_path / "queries.json"
    dpath.write_text(json.dumps({"queries": []}), encoding="utf-8")
    payload = LabelDrafts.build(dpath)
    assert payload["verdicts"] == {}
    assert payload["source"] == "model-drafted"


def test_annotation_store_reads_source(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({"source": "model-drafted", "grades": {}, "verdicts": {}}), encoding="utf-8")
    assert AnnotationStore(path).source == "model-drafted"
    assert AnnotationStore(tmp_path / "missing.json").source == "human"


def test_annotation_store_save_writes_source(tmp_path):
    path = tmp_path / "labels.json"
    store = AnnotationStore(path)
    store.set_grade("q", "p", 1)
    store.save()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["source"] == "human"


def test_annotation_store_saves_yaml_and_reloads(tmp_path):
    path = tmp_path / "human_labels.yaml"
    store = AnnotationStore(path)
    store.set_grade("q1", "p1", 2)
    store.set_verdict("q1", "faithfulness", 4)
    store.save()
    text = path.read_text(encoding="utf-8")
    assert "grades:" in text and "verdicts:" in text
    reloaded = AnnotationStore(path)
    assert reloaded.grades == {"q1": {"p1": 2}}
    assert reloaded.verdicts == {"q1": {"faithfulness": 4}}
    assert reloaded.source == "human"


def test_label_drafts_write_yaml(tmp_path):
    from chunking_core import LabelDrafts

    dpath = tmp_path / "queries.yaml"
    dpath.write_text(
        "queries:\n- query_id: q1\n  relevant_passages:\n  - id: q1-p1\n    text: a\n    grade: 3\n",
        encoding="utf-8",
    )
    out = tmp_path / "draft.yaml"
    LabelDrafts.write(out, dpath)
    text = out.read_text(encoding="utf-8")
    assert "source: model-drafted" in text
    assert "q1-p1: 3" in text
