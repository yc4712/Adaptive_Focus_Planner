"""Tests for evaluation.run_real_evaluation."""

import json
from pathlib import Path

from evaluation.run_real_evaluation import (
    PredictionOutcome,
    all_real_metrics,
    derive_counterfactual,
    group_and_sort,
    load_real_sessions,
    per_user_breakdown,
)


# --- counterfactual logic ---------------------------------------------------

def test_derive_counterfactual_completed_when_under_recommendation():
    """If recommendation is below or equal to actual, the user could have
    completed it comfortably."""
    assert derive_counterfactual(recommended=25, actual=60) == "completed"
    assert derive_counterfactual(recommended=60, actual=60) == "completed"


def test_derive_counterfactual_completed_with_small_overshoot():
    """Small overshoots (<= 5 min) are forgiving -- still completed."""
    assert derive_counterfactual(recommended=65, actual=60) == "completed"


def test_derive_counterfactual_interrupted_with_moderate_overshoot():
    assert derive_counterfactual(recommended=70, actual=60) == "interrupted"
    assert derive_counterfactual(recommended=75, actual=60) == "interrupted"


def test_derive_counterfactual_abandoned_with_large_overshoot():
    assert derive_counterfactual(recommended=80, actual=60) == "abandoned"
    assert derive_counterfactual(recommended=90, actual=60) == "abandoned"


# --- data loading -----------------------------------------------------------

def test_load_real_sessions_drops_outliers(tmp_path: Path):
    payload = [
        {"user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 45, "outcome": "completed",
         "energy": 4, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-01T09:00:00+00:00",
         "is_duration_outlier": False},
        {"user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 700, "outcome": "completed",
         "energy": 4, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-02T09:00:00+00:00",
         "is_duration_outlier": True},
    ]
    sessions_path = tmp_path / "sessions.json"
    sessions_path.write_text(json.dumps(payload))
    loaded = load_real_sessions(sessions_path, drop_outliers=True, min_user_sessions=1)
    assert len(loaded) == 1
    assert loaded[0]["actual_sustainable_focus"] == 45


def test_load_real_sessions_drops_other_task_type(tmp_path: Path):
    payload = [
        {"user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 45, "outcome": "completed",
         "energy": 4, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-01T09:00:00+00:00",
         "is_duration_outlier": False},
        {"user_id": "u1", "task_type": "other", "time_of_day": "first",
         "actual_sustainable_focus": 60, "outcome": "completed",
         "energy": 4, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-02T09:00:00+00:00",
         "is_duration_outlier": False},
    ]
    sessions_path = tmp_path / "sessions.json"
    sessions_path.write_text(json.dumps(payload))
    loaded = load_real_sessions(sessions_path, min_user_sessions=1)
    assert len(loaded) == 1
    assert loaded[0]["task_type"] == "coding"


def test_load_real_sessions_drops_users_with_too_few_sessions(tmp_path: Path):
    """min_user_sessions=2 means users with only 1 session get dropped --
    they can't support chronological prediction."""
    payload = [
        {"user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 45, "outcome": "completed",
         "energy": 4, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-01T09:00:00+00:00",
         "is_duration_outlier": False},
        {"user_id": "u2", "task_type": "writing", "time_of_day": "late",
         "actual_sustainable_focus": 30, "outcome": "completed",
         "energy": 3, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-01T19:00:00+00:00",
         "is_duration_outlier": False},
        {"user_id": "u2", "task_type": "writing", "time_of_day": "late",
         "actual_sustainable_focus": 35, "outcome": "completed",
         "energy": 3, "difficulty": 3, "urgency": 2,
         "timestamp": "2026-04-02T19:00:00+00:00",
         "is_duration_outlier": False},
    ]
    sessions_path = tmp_path / "sessions.json"
    sessions_path.write_text(json.dumps(payload))
    loaded = load_real_sessions(sessions_path, min_user_sessions=2)
    assert len(loaded) == 2
    assert all(s["user_id"] == "u2" for s in loaded)


def test_group_and_sort_orders_by_timestamp():
    sessions = [
        {"user_id": "u1", "timestamp": "2026-04-03T09:00:00+00:00", "actual_sustainable_focus": 30},
        {"user_id": "u1", "timestamp": "2026-04-01T09:00:00+00:00", "actual_sustainable_focus": 45},
        {"user_id": "u1", "timestamp": "2026-04-02T09:00:00+00:00", "actual_sustainable_focus": 50},
    ]
    by_user = group_and_sort(sessions)
    timestamps = [s["timestamp"] for s in by_user["u1"]]
    assert timestamps == sorted(timestamps)


# --- metrics ----------------------------------------------------------------

def _outcome(rec, actual, real="completed"):
    return PredictionOutcome(
        user_id="u",
        task_type="coding",
        time_of_day="first",
        n_history=1,
        recommended_focus=rec,
        actual_focus=actual,
        real_outcome=real,
        counterfactual_outcome=derive_counterfactual(rec, actual),
    )


def test_metrics_mae_basic():
    outcomes = [
        _outcome(rec=25, actual=30),  # error 5
        _outcome(rec=30, actual=20),  # error 10
        _outcome(rec=40, actual=40),  # error 0
    ]
    metrics = all_real_metrics(outcomes)
    assert metrics["n_predictions"] == 3
    assert metrics["mae_focus_minutes"] == 5.0


def test_metrics_counterfactual_rates():
    outcomes = [
        _outcome(rec=25, actual=30),  # completed (under-recommend)
        _outcome(rec=40, actual=30),  # interrupted (overshoot 10)
        _outcome(rec=50, actual=30),  # abandoned (overshoot 20)
        _outcome(rec=30, actual=30),  # completed
    ]
    metrics = all_real_metrics(outcomes)
    assert metrics["counterfactual_completion_rate"] == 0.5
    assert metrics["counterfactual_interruption_rate"] == 0.25
    assert metrics["counterfactual_abandonment_rate"] == 0.25


def test_metrics_handle_empty():
    metrics = all_real_metrics([])
    assert metrics["n_predictions"] == 0
    assert metrics["mae_focus_minutes"] == 0.0


def test_per_user_breakdown_groups_correctly():
    outcomes_by_planner = {
        "fixed_25": [
            PredictionOutcome("u1", "coding", "first", 1, 25, 30, "completed", "completed"),
            PredictionOutcome("u2", "writing", "late", 1, 25, 60, "completed", "completed"),
        ],
    }
    rows = per_user_breakdown(outcomes_by_planner)
    by_user = {r["user_id"]: r for r in rows}
    assert by_user["u1"]["mae_focus_minutes"] == 5.0
    assert by_user["u2"]["mae_focus_minutes"] == 35.0
