"""Unit tests for the tuning sweep types and CLI parsing."""

from chunking_core import Corpus, Evaluator, SweepResult, TuningSweep
from chunking_core.sweep import SweepCli


def test_sweep_result_fields():
    row = SweepResult(
        size=300,
        overlap_fraction=0.2,
        chunks=40,
        hit_rate=1.0,
        mrr=0.913,
    )
    assert row.size == 300
    assert row.overlap_fraction == 0.2
    assert row.chunks == 40
    assert row.hit_rate == 1.0
    assert row.mrr == 0.913


def test_tuning_sweep_defaults_to_dev_split():
    sweep = TuningSweep(
        corpus=Corpus(),
        evaluator=Evaluator(),
        sizes=[300],
        overlaps=[0.0],
    )
    assert sweep.split == "dev"
    assert sweep.k == 5
    assert sweep.kinds is None
    assert sweep.sizes == [300]
    assert sweep.overlaps == [0.0]


def test_tuning_sweep_accepts_explicit_split_and_kinds():
    sweep = TuningSweep(
        corpus=Corpus(),
        evaluator=Evaluator(),
        sizes=[300, 500],
        overlaps=[0.0, 0.1],
        kinds=["markdown"],
        split="test",
        k=3,
    )
    assert sweep.split == "test"
    assert sweep.k == 3
    assert sweep.kinds == ["markdown"]


def test_sweep_cli_argument_defaults():
    parser = SweepCli()._parser
    args = parser.parse_args([])
    assert args.sizes == [300, 500, 800, 1000]
    assert args.overlaps == [0.0, 0.1, 0.2]
    assert args.split == "dev"
    assert args.k == 5
    assert args.kinds is None
    assert args.dataset is None


def test_sweep_cli_accepts_overrides():
    parser = SweepCli()._parser
    args = parser.parse_args(
        ["--sizes", "300", "500", "--overlaps", "0", "0.2", "--split", "test", "--k", "3"]
    )
    assert args.sizes == [300, 500]
    assert args.overlaps == [0.0, 0.2]
    assert args.split == "test"
    assert args.k == 3


def test_report_is_ranked_by_hit_rate_then_mrr(capsys):
    sweep = TuningSweep(corpus=Corpus(), evaluator=Evaluator(), sizes=[], overlaps=[])
    results = [
        SweepResult(size=800, overlap_fraction=0.0, chunks=15, hit_rate=0.929, mrr=0.700),
        SweepResult(size=300, overlap_fraction=0.2, chunks=40, hit_rate=1.0, mrr=0.913),
        SweepResult(size=300, overlap_fraction=0.0, chunks=40, hit_rate=1.0, mrr=0.901),
    ]

    sweep.report(results)
    out = capsys.readouterr().out

    assert out.index("300") < out.index("800")
    first_300 = out.find("20%")
    second_300 = out.find("0%")
    assert first_300 < second_300
