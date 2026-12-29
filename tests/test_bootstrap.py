"""Unit tests for the bootstrap interval helpers."""

from chunking_core.bootstrap import Bootstrap


def test_interval_mean_equals_sample_mean():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    interval = Bootstrap(seed=42, resamples=1000).interval(values)
    assert interval.mean == sum(values) / len(values)


def test_interval_is_reproducible():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    a = Bootstrap(seed=7).interval(values)
    b = Bootstrap(seed=7).interval(values)
    assert a == b


def test_constant_input_yields_degenerate_interval():
    interval = Bootstrap(seed=1, resamples=500).interval([1.0, 1.0, 1.0, 1.0])
    assert interval.mean == 1.0
    assert interval.low == 1.0
    assert interval.high == 1.0


def test_interval_contains_mean():
    values = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    interval = Bootstrap(seed=3).interval(values)
    assert interval.low <= interval.mean <= interval.high


def test_paired_of_identical_lists_contains_zero():
    values = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    interval = Bootstrap(seed=5).paired(values, values)
    assert interval.mean == 0.0
    assert interval.low <= 0.0 <= interval.high
    assert not interval.significant


def test_paired_detects_dominant_difference():
    a = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    interval = Bootstrap(seed=11).paired(a, b)
    assert interval.mean == 1.0
    assert interval.significant
    assert interval.low > 0.0


def test_aligned_values_matches_by_question():
    a = [{"question": "q1", "hit": 1.0}, {"question": "q2", "hit": 0.0}]
    b = [{"question": "q2", "hit": 1.0}, {"question": "q1", "hit": 0.0}]  # reversed order
    a_vals, b_vals = Bootstrap.aligned_values(a, b, "hit")
    assert a_vals == [1.0, 0.0]
    assert b_vals == [0.0, 1.0]  # aligned by question, not position


def test_per_query_values_extracts_floats():
    details = [{"hit": 1, "rr": 0.5}, {"hit": 0, "rr": 0.0}]
    assert Bootstrap.per_query_values(details, "hit") == [1.0, 0.0]
    assert Bootstrap.per_query_values(details, "rr") == [0.5, 0.0]


def test_interval_format():
    interval = Bootstrap(seed=1).interval([1.0, 1.0, 1.0, 1.0])
    assert interval.format("pct") == "100.0% [100.0%, 100.0%]"
    assert interval.format("dec") == "1.000 [1.000, 1.000]"
    assert interval.format("int") == "1 [1, 1]"
