"""Unit tests for experiment provenance records, storage and compatibility."""

import json

import pytest

from chunking_core import (
    CompatibilityGuard,
    DatasetInfo,
    EnvironmentInfo,
    ExperimentConfig,
    ExperimentRun,
    RunRecorder,
    RunStore,
    StrategyResult,
)


def make_dataset_file(tmp_path, version="2.0.0", queries=None):
    path = tmp_path / "queries.json"
    queries = queries if queries is not None else [{"question": "q", "relevant_passages": []}]
    path.write_text(
        json.dumps({"schema": "chunking-eval", "version": version, "queries": queries}),
        encoding="utf-8",
    )
    return path


def make_config(**overrides):
    values = dict(
        kinds=["markdown", "html"],
        split="test",
        ks=[1, 5],
        seed=42,
        resamples=2000,
        embedding_model="nomic-embed-text",
        embedding_base_url="http://localhost:11434",
        qdrant_url="http://localhost:6333",
        collection_prefix="chunking",
    )
    values.update(overrides)
    return ExperimentConfig(**values)


def make_result(name="01 Fixed character", k=5, hit=0.9):
    return StrategyResult(
        strategy=name,
        note="",
        metrics={k: {"queries": 2, "hit_rate": hit, "mrr": 0.8}},
        details={k: [{"question": "q", "hit": 1.0}]},
    )


def make_run(tmp_path, *, version="2.0.0", queries=None, config=None, strategy="01 Fixed character"):
    dataset = DatasetInfo.from_file(make_dataset_file(tmp_path, version, queries))
    recorder = RunRecorder(tmp_path / "runs")
    return recorder.record(dataset=dataset, config=config or make_config(), results=[make_result(strategy)])


def make_dataset(tmp_path, version="2.0.0", queries=None):
    return DatasetInfo.from_file(make_dataset_file(tmp_path, version, queries))


def test_dataset_info_reads_version_sha_and_count(tmp_path):
    path = make_dataset_file(tmp_path, version="3.1.0", queries=[{"question": "a"}, {"question": "b"}])
    info = DatasetInfo.from_file(path)
    assert info.version == "3.1.0"
    assert info.queries == 2
    assert len(info.sha256) == 64
    assert info.path == "queries.json"


def test_dataset_sha_changes_when_content_changes(tmp_path):
    first = make_dataset_file(tmp_path, "2.0.0", [{"question": "a"}])
    sha_a = DatasetInfo.from_file(first).sha256
    make_dataset_file(tmp_path, "2.0.0", [{"question": "b"}])
    sha_b = DatasetInfo.from_file(first).sha256
    assert sha_a != sha_b


def test_environment_capture_includes_python_and_packages():
    env = EnvironmentInfo.capture()
    assert env.python
    assert "chunking-core" in env.packages
    assert env.packages["chunking-core"] != "not-installed"


def test_run_id_is_deterministic_for_same_conditions(tmp_path):
    dataset = make_dataset(tmp_path)
    config = make_config()
    first = RunRecorder.make_run_id(dataset, config)
    second = RunRecorder.make_run_id(dataset, config)
    # Same conditions -> same trailing hash (timestamps may differ).
    assert first.split("-")[-1] == second.split("-")[-1]


def test_run_id_changes_when_config_changes(tmp_path):
    dataset = make_dataset(tmp_path)
    first = RunRecorder.make_run_id(dataset, make_config(ks=[5]))
    second = RunRecorder.make_run_id(dataset, make_config(ks=[10]))
    assert first.split("-")[-1] != second.split("-")[-1]


def test_record_save_and_reload_roundtrip(tmp_path):
    run = make_run(tmp_path)
    recorder = RunRecorder(tmp_path / "runs")
    json_path = recorder.save(run)

    assert json_path.is_file()
    assert json_path.with_suffix(".csv").is_file()

    stored = RunStore(tmp_path / "runs").load(run.run_id)
    assert stored.run_id == run.run_id
    assert stored.config.kinds == ["markdown", "html"]
    assert stored.dataset.version == "2.0.0"
    assert stored.results[0].strategy == "01 Fixed character"
    assert stored.results[0].metrics[5]["hit_rate"] == 0.9
    # raw per-query details survive
    assert stored.results[0].details[5][0]["question"] == "q"


def test_csv_has_one_row_per_strategy_and_depth(tmp_path):
    dataset = make_dataset(tmp_path)
    config = make_config(ks=[1, 5])
    results = [
        StrategyResult(
            strategy="A",
            metrics={1: {"queries": 2, "hit_rate": 0.5}, 5: {"queries": 2, "hit_rate": 0.9}},
            details={1: [], 5: []},
            operational={"chunks": 7, "index_seconds": 1.5, "tokens_avg": 42.0},
        ),
        StrategyResult(
            strategy="B",
            metrics={1: {"queries": 2, "hit_rate": 0.6}, 5: {"queries": 2, "hit_rate": 1.0}},
            details={1: [], 5: []},
            operational={"chunks": 9, "index_seconds": 2.0, "tokens_avg": 33.0},
        ),
    ]
    recorder = RunRecorder(tmp_path / "runs")
    run = recorder.record(dataset=dataset, config=config, results=results)
    path = recorder.save(run)

    lines = path.with_suffix(".csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 + 4  # header + 2 strategies * 2 depths
    header = lines[0].split(",")
    assert "chunks" in header and "index_seconds" in header
    import csv

    rows = list(csv.DictReader(lines))
    assert rows[0]["chunks"] == "7"
    assert rows[0]["index_seconds"] == "1.5"


def test_operational_field_roundtrips_through_run_dict(tmp_path):
    dataset = make_dataset(tmp_path)
    results = [make_result()]
    results[0].operational = {"chunks": 5, "index_seconds": 0.5}
    recorder = RunRecorder(tmp_path / "runs")
    run = recorder.record(dataset=dataset, config=make_config(), results=results)
    restored = ExperimentRun.from_dict(run.to_dict())
    assert restored.results[0].operational == {"chunks": 5, "index_seconds": 0.5}


def test_store_lists_newest_first_and_latest(tmp_path):
    dataset = make_dataset(tmp_path)
    config = make_config()
    recorder = RunRecorder(tmp_path / "runs")
    first = recorder.record(dataset=dataset, config=config, results=[make_result()])
    # avoid id clash within the same second
    second = ExperimentRun(
        run_id="99999999T000000Z-deadbeef",
        created_at=first.created_at,
        dataset=first.dataset,
        environment=first.environment,
        config=config,
        results=first.results,
    )
    recorder.save(first)
    recorder.save(second)

    store = RunStore(tmp_path / "runs")
    ids = store.list_ids()
    assert ids[0] == second.run_id  # newest id sorts first
    assert len(store.latest(2)) == 2


def test_store_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunStore(tmp_path / "runs").load("nope")


def test_strategy_result_and_run_dict_roundtrip(tmp_path):
    run = make_run(tmp_path)
    restored = ExperimentRun.from_dict(run.to_dict())
    assert restored.run_id == run.run_id
    assert restored.dataset.sha256 == run.dataset.sha256
    assert restored.environment.packages == run.environment.packages
    assert restored.environment.git_commit == run.environment.git_commit
    assert restored.environment.git_dirty == run.environment.git_dirty
    assert restored.results[0].note == ""
    assert restored.results[0].metrics[5]["queries"] == 2


def test_compatibility_identical_runs_have_no_issues(tmp_path):
    dataset = make_dataset(tmp_path)
    a = ExperimentRun("a", "t", dataset, EnvironmentInfo.capture(), make_config(), [])
    b = ExperimentRun("b", "t", dataset, EnvironmentInfo.capture(), make_config(), [])
    assert CompatibilityGuard.issues(a, b) == []


def test_compatibility_detects_dataset_content_change(tmp_path):
    dataset_a = make_dataset(tmp_path, queries=[{"question": "a"}])
    dataset_b = make_dataset(tmp_path, queries=[{"question": "b"}])
    a = ExperimentRun("a", "t", dataset_a, EnvironmentInfo.capture(), make_config(), [])
    b = ExperimentRun("b", "t", dataset_b, EnvironmentInfo.capture(), make_config(), [])
    problems = CompatibilityGuard.issues(a, b)
    assert any("sha256" in p for p in problems)


def test_compatibility_detects_kind_and_split_differences(tmp_path):
    dataset = make_dataset(tmp_path)
    env = EnvironmentInfo.capture()
    a = ExperimentRun("a", "t", dataset, env, make_config(kinds=["markdown"]), [])
    b = ExperimentRun("b", "t", dataset, env, make_config(kinds=["markdown", "html"]), [])
    c = ExperimentRun("c", "t", dataset, env, make_config(split=None), [])
    assert any("kinds" in p for p in CompatibilityGuard.issues(a, b))
    assert any("split" in p for p in CompatibilityGuard.issues(a, c))


def test_compatibility_detects_no_common_depth(tmp_path):
    dataset = make_dataset(tmp_path)
    env = EnvironmentInfo.capture()
    a = ExperimentRun("a", "t", dataset, env, make_config(ks=[1, 3]), [])
    b = ExperimentRun("b", "t", dataset, env, make_config(ks=[5, 10]), [])
    assert any("depth" in p for p in CompatibilityGuard.issues(a, b))


def test_require_compatible_raises_on_issues(tmp_path):
    dataset = make_dataset(tmp_path)
    env = EnvironmentInfo.capture()
    a = ExperimentRun("a", "t", dataset, env, make_config(kinds=["markdown"]), [])
    b = ExperimentRun("b", "t", dataset, env, make_config(kinds=["html"]), [])
    with pytest.raises(ValueError):
        CompatibilityGuard.require_compatible(a, b)


def test_run_record_carries_end_time_duration_and_warnings(tmp_path):
    dataset = make_dataset(tmp_path)
    recorder = RunRecorder(tmp_path / "runs")
    run = recorder.record(
        dataset=dataset,
        config=make_config(),
        results=[make_result()],
        duration_seconds=12.5,
        warnings=["slow embedding"],
    )
    assert run.finished_at
    assert run.duration_seconds == 12.5
    assert run.warnings == ["slow embedding"]

    restored = ExperimentRun.from_dict(run.to_dict())
    assert restored.duration_seconds == 12.5
    assert restored.warnings == ["slow embedding"]
    assert restored.finished_at == run.finished_at


def test_store_ignores_non_run_json_files(tmp_path):
    dataset = make_dataset(tmp_path)
    recorder = RunRecorder(tmp_path / "runs")
    run = recorder.record(dataset=dataset, config=make_config(), results=[make_result()])
    recorder.save(run)
    (tmp_path / "runs" / "rag-llm.json").write_text('{"schema": "chunking-rag-report"}', encoding="utf-8")
    assert RunStore(tmp_path / "runs").list_ids() == [run.run_id]


def test_strategy_result_params_roundtrip(tmp_path):
    dataset = make_dataset(tmp_path)
    result = make_result()
    result.params = {"chunk_size": 800, "overlap": 120}
    run = RunRecorder(tmp_path / "runs").record(dataset=dataset, config=make_config(), results=[result])
    restored = ExperimentRun.from_dict(run.to_dict())
    assert restored.results[0].params == {"chunk_size": 800, "overlap": 120}


def test_config_digest_and_run_documents_roundtrip(tmp_path):
    dataset = make_dataset(tmp_path)
    config = make_config(embedding_model_digest="abc123")
    recorder = RunRecorder(tmp_path / "runs")
    run = recorder.record(
        dataset=dataset, config=config, results=[make_result()], documents=6
    )
    assert run.documents == 6
    assert run.config.embedding_model_digest == "abc123"
    restored = ExperimentRun.from_dict(run.to_dict())
    assert restored.documents == 6
    assert restored.config.embedding_model_digest == "abc123"


def test_run_id_suffix_and_store_accepts_it(tmp_path):
    dataset = make_dataset(tmp_path)
    recorder = RunRecorder(tmp_path / "runs")
    first = recorder.record(dataset=dataset, config=make_config(), results=[make_result()], suffix="-r0")
    second = recorder.record(dataset=dataset, config=make_config(), results=[make_result()], suffix="-r1")
    assert first.run_id.endswith("-r0")
    assert second.run_id.endswith("-r1")
    recorder.save(first)
    recorder.save(second)
    ids = RunStore(tmp_path / "runs").list_ids()
    assert first.run_id in ids and second.run_id in ids
    assert RunStore(tmp_path / "runs").load(first.run_id).run_id == first.run_id
