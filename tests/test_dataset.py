"""Unit tests for the BenchmarkDataset abstraction and benchmark profiles."""

import json
from pathlib import Path

import pytest

from chunking_core import (
    PROFILES,
    BenchmarkDataset,
    DatasetRegistry,
    DatasetValidation,
    Evaluator,
    Corpus,
    Settings,
)
from chunking_core.dataset import scope_lines


def write_dataset(root: Path, *, query_id="q1", passages=None, manifest=True, relevance=None,
                  documents=None):
    (root / "documents").mkdir(parents=True, exist_ok=True)
    documents = documents or {"handbook.md": "# T\n\nInvoices are due fourteen days after issuance.\n"}
    for name, text in documents.items():
        (root / "documents" / name).write_text(text, encoding="utf-8")
    entries = [
        {
            "query_id": query_id,
            "question": "When are invoices due?",
            "kind": "markdown",
            "split": "test",
            "relevant_passages": passages
            or [{"text": "due fourteen days after issuance", "grade": 3, "id": f"{query_id}-p1"}],
            "expected_answer": "fourteen days after issuance",
        }
    ]
    payload = {"schema": "chunking-eval", "version": "9.9.9", "name": "temp", "queries": entries}
    (root / "queries.json").write_text(json.dumps(payload), encoding="utf-8")
    if manifest:
        (root / "manifest.json").write_text(
            json.dumps({"name": "temp", "version": "9.9.9", "license": "CC0", "provenance": "test"}),
            encoding="utf-8",
        )
    if relevance is not None:
        (root / "relevance.json").write_text(json.dumps(relevance), encoding="utf-8")
    return root


# --- demo dataset ---------------------------------------------------------

def test_demo_dataset_metadata_and_documents():
    dataset = BenchmarkDataset.open("demo")
    meta = dataset.metadata()
    assert meta.name == "demo"
    assert meta.license == "MIT"
    assert meta.purpose == "demo"
    docs = dataset.load_documents()
    assert len(docs) == 8
    assert {doc.metadata["kind"] for doc in docs} >= {"markdown", "pdf", "guide"}


def test_demo_dataset_queries_and_validation():
    dataset = BenchmarkDataset.open("demo")
    assert len(dataset.load_queries()) == 134
    assert len(dataset.load_queries(split="test")) > 0
    validation = dataset.validate()
    assert validation.ok, validation.errors
    assert validation.warnings == ()


def test_demo_dataset_relevance_has_query_and_passage_ids():
    relevance = BenchmarkDataset.open("demo").load_relevance()
    assert len(relevance) == 134
    first = next(iter(relevance))
    assert relevance[first]


# --- directory layout -----------------------------------------------------

def test_open_directory_dataset(tmp_path):
    root = write_dataset(tmp_path / "myds")
    dataset = BenchmarkDataset.open(str(root))
    meta = dataset.metadata()
    assert meta.name == "temp"
    assert meta.license == "CC0"
    assert len(dataset.load_documents()) == 1
    assert len(dataset.load_queries(split="test")) == 1
    assert dataset.validate().ok


def test_relevance_overrides_embedded_grade(tmp_path):
    root = write_dataset(tmp_path / "ds", relevance={"q1": {"q1-p1": 1}})
    dataset = BenchmarkDataset.open(str(root))
    assert dataset.load_relevance()["q1"]["q1-p1"] == 1


def test_validate_reports_passage_not_found(tmp_path):
    root = write_dataset(
        tmp_path / "ds",
        passages=[{"text": "a passage not in the document", "grade": 3, "id": "q1-p1"}],
    )
    validation = BenchmarkDataset.open(str(root)).validate()
    assert not validation.ok
    assert any("not found" in e for e in validation.errors)


def test_validate_reports_duplicate_query_ids(tmp_path):
    root = write_dataset(tmp_path / "ds")
    data = json.loads((root / "queries.json").read_text())
    data["queries"].append(dict(data["queries"][0]))
    (root / "queries.json").write_text(json.dumps(data), encoding="utf-8")
    validation = BenchmarkDataset.open(str(root)).validate()
    assert any("duplicate query_id" in e for e in validation.errors)


def test_validate_reports_missing_queries_file(tmp_path):
    (tmp_path / "documents").mkdir()
    validation = BenchmarkDataset(tmp_path).validate()
    assert not validation.ok
    assert "queries file missing" in validation.errors[0]


def test_validate_warns_without_manifest(tmp_path):
    root = write_dataset(tmp_path / "ds", manifest=False)
    validation = BenchmarkDataset.open(str(root)).validate()
    assert validation.ok
    assert any("manifest" in w for w in validation.warnings)


def test_registry_lists_demo_and_mini():
    names = DatasetRegistry.names()
    assert names[0] == "demo"
    assert "mini" in names


def test_mini_dataset_validates():
    dataset = BenchmarkDataset.open("mini")
    assert len(dataset.load_queries()) == 3
    assert dataset.validate().ok
    assert dataset.metadata().provenance


def test_open_unknown_dataset_raises():
    with pytest.raises(FileNotFoundError):
        BenchmarkDataset.open("does-not-exist")


# --- profiles -------------------------------------------------------------

def test_profiles_exist_with_claims():
    assert set(PROFILES) == {"demo", "development", "research"}
    assert "illustrative" in PROFILES["demo"].claim.lower()
    assert PROFILES["development"].split == "dev"
    assert PROFILES["research"].repetition >= PROFILES["demo"].repetition


def test_registry_profile_default_and_unknown():
    assert DatasetRegistry.profile(None).name == "demo"
    with pytest.raises(ValueError):
        DatasetRegistry.profile("nope")


def test_scope_lines_include_dataset_and_claim():
    meta = BenchmarkDataset.open("demo").metadata()
    lines = scope_lines(PROFILES["demo"], meta, queries=134, split="test", k=5, kinds=["markdown"])
    text = "\n".join(lines)
    assert "Demo benchmark" in text
    assert "demo v2.5.0" in text
    assert "134 queries" in text
    assert "illustrative" in text.lower()
    assert "k=5" in text


# --- integration with corpus/evaluator ------------------------------------

def test_corpus_from_dataset_and_evaluator_with_dataset(tmp_path):
    root = write_dataset(tmp_path / "ds")
    dataset = BenchmarkDataset.open(str(root))
    corpus = Corpus(dataset)
    assert [d.metadata["source"] for d in corpus.load()] == ["handbook.md"]
    evaluator = Evaluator(dataset=dataset)
    cases = evaluator.load(split="test")
    assert len(cases) == 1
    assert cases[0].query_id == "q1"


def test_strategy_uses_dataset_spec(tmp_path):
    from strategy_02_recursive.strategy import RecursiveStrategy

    root = write_dataset(tmp_path / "ds")
    strategy = RecursiveStrategy(Settings(kinds=["markdown"], dataset=str(root)))
    docs = strategy.corpus.load()
    assert [d.metadata["source"] for d in docs] == ["handbook.md"]


# --- benchmark/rag CLI wiring ---------------------------------------------

def test_benchmark_cli_accepts_dataset_and_profile():
    from benchmark.main import BenchmarkCli

    args = BenchmarkCli()._parser.parse_args(["--dataset", "mini", "--profile", "research"])
    assert args.dataset == "mini"
    assert args.profile == "research"


def test_benchmark_runner_exposes_dataset_and_profile():
    from benchmark.main import BenchmarkRunner

    runner = BenchmarkRunner(
        kinds=["markdown"], split="test", ks=[5], seed=1, resamples=10,
        dataset="mini", profile="research", save=False,
    )
    assert runner.dataset.metadata().name == "mini"
    assert runner.profile.name == "research"
    assert runner.profile.repetition == 3


def test_rag_cli_accepts_dataset_and_profile():
    from benchmark.rag import RagBenchmarkCli

    args = RagBenchmarkCli()._parser.parse_args(["--dataset", "mini", "--profile", "demo"])
    assert args.dataset == "mini"
    assert args.profile == "demo"


def test_ablation_cli_and_sweep_cli_accept_dataset():
    from benchmark.ablation import AblationCli
    from chunking_core.sweep import SweepCli

    assert AblationCli()._parser.parse_args(["--dataset", "mini"]).dataset == "mini"
    assert SweepCli()._parser.parse_args(["--dataset", "mini"]).dataset == "mini"


def test_dataset_info_from_dataset_has_name_and_purpose():
    from chunking_core import DatasetInfo

    dataset = BenchmarkDataset.open("mini")
    info = DatasetInfo.from_dataset(dataset, query_count=3)
    assert info.name == "mini"
    assert info.purpose == "demo"
    assert info.version == "1.0.0"
    assert info.queries == 3


def test_validation_summary_text():
    ok = DatasetValidation(warnings=("w",))
    assert ok.ok and "warning" in ok.summary()
    bad = DatasetValidation(errors=("e",))
    assert not bad.ok and "error" in bad.summary()


# --- YAML config and document types --------------------------------------

def test_demo_uses_yaml_config_files():
    dataset = BenchmarkDataset.open("demo")
    assert dataset.queries_path.suffix == ".yaml"
    assert dataset.manifest_path.suffix == ".yaml"
    assert not (dataset.root / "queries.json").exists()


def test_config_resolution_prefers_yaml_over_json(tmp_path):
    root = write_dataset(tmp_path / "both", manifest=False)
    # add a yaml twin with a different version; yaml must win over the .json
    (root / "queries.yaml").write_text(
        "schema: chunking-eval\nversion: 3.0.0\nname: from-yaml\nqueries: []\n", encoding="utf-8"
    )
    dataset = BenchmarkDataset(root)
    assert dataset.queries_path.name == "queries.yaml"
    assert dataset.metadata().version == "3.0.0"
    assert dataset.metadata().name == "from-yaml"


def test_json_config_still_accepted_as_fallback(tmp_path):
    root = write_dataset(tmp_path / "jsononly")
    dataset = BenchmarkDataset(root)
    assert dataset.queries_path.name == "queries.json"
    assert len(dataset.load_queries()) == 1
    assert dataset.validate().ok


def test_formats_dataset_loads_all_document_types():
    dataset = BenchmarkDataset.open("formats")
    docs = dataset.load_documents()
    kinds = {d.metadata["kind"] for d in docs}
    assert kinds == {"csv", "yaml", "xml", "docx", "rst", "toml"}
    assert len(docs) == 6
    parsers = {d.metadata["source"]: d.metadata["parser"] for d in docs}
    assert parsers["events.csv"] == "CsvFileParser"
    assert parsers["policy.docx"] == "DocxFileParser"
    assert parsers["deployment.yaml"] == "TextFileParser"


def test_formats_dataset_validates_and_has_queries():
    dataset = BenchmarkDataset.open("formats")
    assert len(dataset.load_queries()) == 12
    assert dataset.validate().ok, dataset.validate().errors


def test_formats_dataset_is_listed_by_registry():
    names = DatasetRegistry.names()
    assert {"demo", "mini", "formats"} <= set(names)


def test_suffix_kinds_cover_new_document_types():
    from chunking_core.dataset import SUFFIX_KINDS

    assert SUFFIX_KINDS[".docx"] == "docx"
    assert SUFFIX_KINDS[".csv"] == "csv"
    assert SUFFIX_KINDS[".tsv"] == "csv"
    assert SUFFIX_KINDS[".yaml"] == "yaml"
    assert SUFFIX_KINDS[".xml"] == "xml"
    assert SUFFIX_KINDS[".rst"] == "rst"
    assert SUFFIX_KINDS[".toml"] == "toml"
    assert SUFFIX_KINDS[".js"] == "code"
    assert SUFFIX_KINDS[".json"] == "json"


def test_unknown_suffix_falls_back_to_text_kind(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "notes.weird").write_text("hello", encoding="utf-8")
    (tmp_path / "queries.json").write_text('{"queries": []}', encoding="utf-8")
    docs = BenchmarkDataset(tmp_path).load_documents()
    assert [d.metadata["kind"] for d in docs] == ["text"]


# --- relevance.yaml wired into scoring ------------------------------------

def test_external_relevance_overrides_grade_in_load_queries(tmp_path):
    root = write_dataset(tmp_path / "ds", relevance={"q1": {"q1-p1": 1}})
    dataset = BenchmarkDataset(root)
    cases = dataset.load_queries()
    assert cases[0].passages[0].grade == 1  # was 3 in queries.yaml


def test_external_relevance_partial_override_keeps_other_grades(tmp_path):
    root = write_dataset(
        tmp_path / "ds",
        passages=[
            {"text": "due fourteen days after issuance", "grade": 3, "id": "q1-p1"},
            {"text": "Invoices are due", "grade": 2, "id": "q1-p2"},
        ],
        relevance={"q1": {"q1-p1": 1}},
    )
    cases = BenchmarkDataset(root).load_queries()
    assert [(p.id, p.grade) for p in cases[0].passages] == [("q1-p1", 1), ("q1-p2", 2)]


def test_external_relevance_unknown_ids_do_not_break_loading(tmp_path):
    root = write_dataset(
        tmp_path / "ds",
        relevance={"q1": {"unknown-p": 3}, "ghost": {"ghost-p": 1}},
    )
    cases = BenchmarkDataset(root).load_queries()
    assert cases[0].passages[0].grade == 3  # unchanged
    validation = BenchmarkDataset(root).validate()
    assert validation.ok
    assert any("unknown passage id" in w for w in validation.warnings)
    assert any("unknown query_id" in w for w in validation.warnings)


def test_external_relevance_changes_ndcg_score(tmp_path):
    from chunking_core import Evaluator
    from langchain_core.documents import Document

    class Stub:
        def invoke(self, question):
            return [Document(page_content="Invoices are due fourteen days after issuance.")]

    base = write_dataset(tmp_path / "base")
    zero = write_dataset(tmp_path / "zero", relevance={"q1": {"q1-p1": 0}})
    partial = write_dataset(tmp_path / "partial", relevance={"q1": {"q1-p1": 2}})

    def score(root):
        evaluator = Evaluator(dataset=BenchmarkDataset(root))
        cases = evaluator.load()
        return evaluator.score(Stub(), cases, k=5)

    base_metrics = score(base)
    zero_metrics = score(zero)
    partial_metrics = score(partial)

    assert base_metrics.ndcg == 1.0  # grade 3 at rank 1 -> dcg == idcg
    assert zero_metrics.ndcg == 0.0  # grade 0 -> no gain
    assert partial_metrics.ndcg == 1.0  # single passage: grade cancels out
    assert zero_metrics.details[0]["ndcg"] == 0.0
    assert base_metrics.details[0]["ndcg"] == 1.0
