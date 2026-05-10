"""Tests for evaluation.break_quality.

Covers the prescriptive break-range model and the real-data validity
filter used by the run_real_evaluation harness.
"""

from evaluation.break_quality import (
    aggregate_break_quality,
    break_in_range,
    break_prediction_error,
    expected_break_range,
    is_valid_real_break,
    score_plan,
)


def test_expected_break_range_pomodoro():
    """25-min focus -> 5-10 min break by default."""
    rng = expected_break_range(focus_minutes=25, difficulty=3)
    assert rng.min_minutes <= 5 and rng.max_minutes >= 10


def test_expected_break_range_long_block_needs_longer_break():
    """50-min focus deserves at least 10 min break."""
    rng = expected_break_range(focus_minutes=50, difficulty=3)
    assert rng.min_minutes >= 10


def test_expected_break_range_extends_for_120_min_focus():
    """Schema now allows 150-min focus -- range should scale up."""
    rng = expected_break_range(focus_minutes=120, difficulty=3)
    assert rng.max_minutes >= 30


def test_expected_break_range_high_difficulty_widens():
    """Difficulty >= 4 should make the range wider/longer."""
    base = expected_break_range(focus_minutes=45, difficulty=3)
    hard = expected_break_range(focus_minutes=45, difficulty=4)
    assert hard.max_minutes > base.max_minutes


def test_break_in_range_pomodoro_pass():
    assert break_in_range(break_minutes=5, focus_minutes=25)


def test_break_in_range_too_short_after_long_focus_fails():
    assert not break_in_range(break_minutes=5, focus_minutes=55)


def test_break_in_range_too_long_after_short_focus_fails():
    assert not break_in_range(break_minutes=25, focus_minutes=20)


def test_score_plan_all_in_range():
    plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 10, "task": "coding"},
    ]
    score = score_plan(plan, difficulty=3)
    assert score["break_in_range_rate"] >= 0.66


def test_score_plan_punishes_5_min_break_after_50_min_focus():
    plan = [
        {"focus": 50, "break": 5, "task": "coding"},
        {"focus": 50, "break": 5, "task": "coding"},
        {"focus": 50, "break": 5, "task": "coding"},
    ]
    score = score_plan(plan, difficulty=3)
    assert score["break_in_range_rate"] < 0.5
    assert score["too_short_count"] >= 2


def test_aggregate_break_quality_averages_scores():
    plan_a = [
        {"focus": 25, "break": 5}, {"focus": 25, "break": 5}, {"focus": 25, "break": 10},
    ]
    plan_b = [
        {"focus": 50, "break": 5}, {"focus": 50, "break": 5}, {"focus": 50, "break": 5},
    ]
    agg = aggregate_break_quality([score_plan(plan_a), score_plan(plan_b)])
    assert 0 < agg["break_in_range_rate"] < 1
    assert agg["too_short_rate"] > 0


def test_break_prediction_error_basic():
    assert break_prediction_error(10, 5) == 5
    assert break_prediction_error(8, 8) == 0


def test_is_valid_real_break_filters_garbage():
    """The survey data has -710 and 690 as 'breaks'; we should reject."""
    assert is_valid_real_break(15)
    assert not is_valid_real_break(-710)
    assert not is_valid_real_break(690)
    assert not is_valid_real_break(None)
    assert not is_valid_real_break("nonsense")
