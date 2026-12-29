"""Offline tests for the robustness breakdown and overall comparison reports."""

import pytest

from chunking_core import (
    DatasetInfo,
    EnvironmentInfo,
    ExperimentConfig,
    ExperimentRun,
    StrategyResult,
)
from benchmark.report import (
    CompositeScore,
    ParetoFrontier,
    ReportBuilder,
    ReportCli,
    RobustnessBreakdown,
)


def config():
    return ExperimentConfig(
        kinds=["markdown"], split="test", ks=[5], seed=1, resamples=10,
        embedding_model="m", embedding_base_url="u", qdrant_url="q", collection_prefix="c",
    )


def strategy(name, *, mrr=0.8, tokens=100.0, latency=50.0, details=None):
    return StrategyResult(
        strategy=name,
        metrics={5: {"queries": 2, "hit_rate": 0.9, "mrr": mrr, "retrieved_tokens": tokens}},
        details={5: details if details is not None else [
            {"question": "q1", "kind": "markdown", "category": "factual", "difficulty": "easy",
             "hit": 1.0, "rr": 1.0, "ndcg": 1.0, "retrieved_tokens": 40.0},
            {"question": "q2", "kind": "markdown", "category": "multi-hop", "difficulty": "hard",
             "hit": 0.0, "rr": 0.0, "ndcg": 0.0, "retrieved_tokens": 60.0},
        ]},
        operational={"query_latency_p95_ms": latency, "index_seconds": 1.0, "chunks": 4},
    )


def make_run(*strategy_results):
    return ExperimentRun(
        run_id="20261229T000000Z-aaaaaaaa",
        created_at="2026-12-29T00:00:00Z",
        dataset=DatasetInfo(path="queries.json", version="2.0.0", sha256="a" * 64, queries=2),
        environment=EnvironmentInfo("3.12", "linux", {}),
        config=config(),
        results=list(strategy_results),
    )


def test_breakdown_groups_by_category_and_averages():
    details = strategy("A").details[5]
    result = RobustnessBreakdown.summarize(details, "category")
    assert set(result) == {"factual", "multi-hop"}
    assert result["factual"]["hit"] == 1.0
    assert result["multi-hop"]["hit"] == 0.0
    assert result["factual"]["retrieved_tokens"] == 40.0
    assert result["factual"]["n"] == 1


def test_breakdown_handles_missing_field():
    result = RobustnessBreakdown.summarize([{"kind": "markdown", "hit": 1.0}], "category")
    assert "unknown" in result


def test_breakdown_format_contains_rows():
    details = strategy("A").details[5]
    lines = RobustnessBreakdown.format("A", "difficulty", RobustnessBreakdown.summarize(details, "difficulty"))
    text = "\n".join(lines)
    assert "A by difficulty" in text
    assert "easy" in text and "hard" in text


def test_pareto_frontier_dominance():
    points = {
        "fast_good": {"mrr": 0.9, "retrieved_tokens": 50.0, "query_latency_p95_ms": 10.0},
        "slow_ok": {"mrr": 0.8, "retrieved_tokens": 80.0, "query_latency_p95_ms": 50.0},
        "fast_small": {"mrr": 0.9, "retrieved_tokens": 20.0, "query_latency_p95_ms": 60.0},
    }
    assert ParetoFrontier.dominates(points["fast_good"], points["slow_ok"])
    frontier = ParetoFrontier.frontier(points)
    assert "slow_ok" not in frontier
    assert set(frontier) == {"fast_good", "fast_small"}


def test_pareto_points_from_run():
    run = make_run(strategy("A", mrr=0.9, tokens=50, latency=10), strategy("B", mrr=0.8, tokens=80, latency=50))
    points = ParetoFrontier.points(run, 5)
    assert points["A"] == {"mrr": 0.9, "retrieved_tokens": 50.0, "query_latency_p95_ms": 10.0}
    assert ParetoFrontier.frontier(points) == ["A"]


def test_composite_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        CompositeScore({"mrr": 0.5, "tokens": 0.1})
    with pytest.raises(ValueError):
        CompositeScore({"bogus": 1.0})


def test_composite_normalises_and_orders():
    points = {
        "A": {"mrr": 0.9, "retrieved_tokens": 50.0, "query_latency_p95_ms": 10.0},
        "B": {"mrr": 0.5, "retrieved_tokens": 150.0, "query_latency_p95_ms": 90.0},
    }
    scores = CompositeScore({"mrr": 0.5, "tokens": 0.3, "latency": 0.2}).score(points)
    assert scores["A"]["mrr"] == 1.0
    assert scores["B"]["mrr"] == 0.0
    assert scores["A"]["tokens"] == 1.0  # lower tokens better
    assert scores["A"]["composite"] == pytest.approx(1.0)
    assert scores["B"]["composite"] == pytest.approx(0.0)


def test_report_builder_prints_robustness_and_overall(capsys):
    run = make_run(strategy("A"), strategy("B", mrr=0.5))
    builder = ReportBuilder(run, k=5)
    builder.print_robustness(("category",))
    out = capsys.readouterr().out
    assert "Report D" in out
    assert "A by category" in out
    builder.print_overall()
    out = capsys.readouterr().out
    assert "Report E" in out
    assert "Pareto-optimal" in out
    builder.print_composite({"mrr": 1.0})
    out = capsys.readouterr().out
    assert "composite" in out


def test_report_builder_default_k_from_first_metric():
    run = make_run(strategy("A"))
    assert ReportBuilder(run).k == 5


def test_parse_weights():
    assert ReportCli.parse_weights("mrr=0.5,tokens=0.3,latency=0.2") == {
        "mrr": 0.5, "tokens": 0.3, "latency": 0.2
    }
    with pytest.raises(ValueError):
        ReportCli.parse_weights("mrr")


def test_cli_defaults():
    args = ReportCli()._parser.parse_args([])
    assert args.runs_dir == "data/runs"
    assert args.run is None
    assert args.k is None
    assert args.breakdown == "all"
    assert args.weights is None


def test_document_length_buckets_from_corpus():
    buckets = RobustnessBreakdown.document_length_buckets()
    assert set(buckets) == {"markdown", "python", "html", "json", "prose", "longform", "pdf", "guide"}
    assert set(buckets.values()) <= {"short", "medium", "long"}


def test_breakdown_by_document_length():
    details = strategy("A").details[5]
    summary = RobustnessBreakdown.summarize(details, "document_length")
    assert summary  # grouped by the bucket of the query's kind
    assert all("n" in v for v in summary.values())


def test_print_cost_zero_price_and_custom_price(capsys):
    run = make_run(strategy("A", tokens=100.0))
    builder = ReportBuilder(run, k=5)
    builder.print_cost(0.0)
    out = capsys.readouterr().out
    assert "Cost estimate" in out
    assert "0.0000" in out

    builder.print_cost(2.0)
    out = capsys.readouterr().out
    # index tokens 0 + retrieved 100 * queries 2 = 200 tokens -> 0.0004
    assert "0.0004" in out


def test_cli_has_price_and_length_options():
    args = ReportCli()._parser.parse_args(["--price-per-mtok", "0.1", "--breakdown", "document_length"])
    assert args.price_per_mtok == 0.1
    assert args.breakdown == "document_length"


def test_depth_breakdown_summarizes_each_scored_depth():
    result = StrategyResult(
        strategy="A",
        metrics={1: {"queries": 2}, 5: {"queries": 2}},
        details={
            1: [{"kind": "markdown", "hit": 0.5, "rr": 0.5, "ndcg": 0.5, "retrieved_tokens": 20.0}],
            5: [{"kind": "markdown", "hit": 1.0, "rr": 0.9, "ndcg": 1.0, "retrieved_tokens": 100.0}],
        },
    )
    summary = RobustnessBreakdown.summarize_depths(result)
    assert set(summary) == {"k=1", "k=5"}
    assert summary["k=1"]["hit"] == 0.5
    assert summary["k=5"]["retrieved_tokens"] == 100.0
    assert summary["k=5"]["n"] == 1.0


def test_depth_is_valid_breakdown_choice():
    args = ReportCli()._parser.parse_args(["--breakdown", "depth"])
    assert args.breakdown == "depth"


def test_print_robustness_accepts_depth_field(capsys):
    run = make_run(strategy("A"))
    builder = ReportBuilder(run, k=5)
    builder.print_robustness(("depth",))
    out = capsys.readouterr().out
    assert "A by depth" in out
    assert "k=5" in out


def test_depth_breakdown_is_n_weighted_across_kinds():
    # kind A: 3 rows hit 1.0; kind B: 1 row hit 0.0 -> weighted mean 0.75
    rows = [
        {"kind": "a", "hit": 1.0, "rr": 1.0, "ndcg": 1.0, "retrieved_tokens": 10.0}
    ] * 3 + [{"kind": "b", "hit": 0.0, "rr": 0.0, "ndcg": 0.0, "retrieved_tokens": 10.0}]
    result = StrategyResult(strategy="X", metrics={5: {"queries": 4}}, details={5: rows})
    summary = RobustnessBreakdown.summarize_depths(result)
    assert summary["k=5"]["n"] == 4.0
    assert summary["k=5"]["hit"] == pytest.approx(0.75)


def test_overall_table_shows_coverage_column(capsys):
    result = StrategyResult(
        strategy="A",
        metrics={5: {"queries": 2, "mrr": 0.9, "retrieved_tokens": 50.0, "context_completeness": 0.75}},
        details={5: [{"kind": "markdown", "hit": 1.0, "rr": 1.0, "ndcg": 1.0, "retrieved_tokens": 10.0}]},
        operational={"query_latency_p95_ms": 10.0, "index_seconds": 1.0, "chunks": 4},
    )
    run = make_run(result)
    ReportBuilder(run, k=5).print_overall()
    out = capsys.readouterr().out
    assert "coverage" in out
    assert "75.0%" in out
