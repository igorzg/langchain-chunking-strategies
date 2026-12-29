"""Unit tests for the compare CLI (offline, using fabricated runs)."""

import pytest

from chunking_core import DatasetInfo, EnvironmentInfo, ExperimentConfig, ExperimentRun, StrategyResult
from benchmark.compare import CompareCli


def config(**overrides):
    values = dict(
        kinds=["markdown"],
        split="test",
        ks=[5],
        seed=42,
        resamples=100,
        embedding_model="m",
        embedding_base_url="u",
        qdrant_url="q",
        collection_prefix="c",
    )
    values.update(overrides)
    return ExperimentConfig(**values)


def dataset(version="2.0.0", sha="a" * 64):
    return DatasetInfo(path="queries.json", version=version, sha256=sha, queries=2)


def run(run_id, *, version="2.0.0", sha="a" * 64, cfg=None, hit=0.9, operational=None):
    return ExperimentRun(
        run_id=run_id,
        created_at="2026-12-29T00:00:00Z",
        dataset=dataset(version, sha),
        environment=EnvironmentInfo("3.12", "linux", {}),
        config=cfg or config(),
        results=[
            StrategyResult(
                strategy="01 Fixed character",
                metrics={5: {"queries": 2, "hit_rate": hit, "mrr": 0.8}},
                details={5: []},
                operational=operational or {},
            )
        ],
    )


def test_compare_prints_operational_delta_when_present(capsys):
    base = run("a", hit=0.5, operational={"chunks": 12, "index_seconds": 2.0, "tokens_avg": 100.0})
    target = run("b", hit=0.5, operational={"chunks": 8, "index_seconds": 1.0, "tokens_avg": 80.0})

    CompareCli._compare(base, target, force=False)
    out = capsys.readouterr().out
    assert "operational" in out
    assert "chunks" in out
    assert "-4.000" in out
    assert "-1.000" in out


def test_compare_refuses_incompatible_runs(capsys):
    CompareCli._compare(run("a", version="1.0.0"), run("b", version="2.0.0"), force=False)
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert "dataset version differs" in out


def test_compare_force_prints_warning_and_deltas(capsys):
    CompareCli._compare(run("a", version="1.0.0", hit=0.5), run("b", version="2.0.0", hit=0.9), force=True)
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "hit_rate" in out
    assert "+0.4000" in out


def test_compare_compatible_runs_shows_delta(capsys):
    CompareCli._compare(run("a", hit=0.5), run("b", hit=0.75), force=False)
    out = capsys.readouterr().out
    assert "REFUSED" not in out
    assert "hit_rate" in out
    assert "+0.2500" in out


def test_resolve_with_fewer_than_two_runs_exits(tmp_path):
    from chunking_core import RunStore

    with pytest.raises(SystemExit):
        CompareCli._resolve(RunStore(tmp_path), None, None)
