import random

from evaluation.metrics import (
    adherence_rate,
    all_metrics,
    average_productive_minutes,
    completion_rate,
    interruption_rate,
    mean_absolute_prediction_error,
)
from evaluation.simulator import SessionOutcome, simulate_session
from evaluation.synthetic_users import generate_users

# --- synthetic users -------------------------------------------------------

def test_generate_users_deterministic():
    a = generate_users(5, seed=42)
    b = generate_users(5, seed=42)
    assert [u.focus_minutes for u in a] == [u.focus_minutes for u in b]


def test_generate_users_count():
    assert len(generate_users(7, seed=0)) == 7


def test_generate_users_have_all_task_combos():
    user = generate_users(1, seed=0)[0]
    assert {"coding", "writing", "reading", "admin"}.issubset(user.focus_minutes.keys())
    for task in ("coding", "writing", "reading", "admin"):
        assert {"morning", "afternoon", "evening"}.issubset(
            user.focus_minutes[task].keys()
        )


# --- simulator -------------------------------------------------------------

def test_simulator_completed_when_recommendation_within_capacity():
    user = generate_users(1, seed=0)[0]
    # We pick a block well below the user's true focus and disable the
    # interruption lottery by seeding the rng on a value where it doesn't
    # fire.
    rng = random.Random(0)
    plan_block = {"task": "coding", "focus": 15}  # everyone can do 15 min
    outcome = simulate_session(user, plan_block, "morning", rng)
    assert outcome.outcome in {"completed", "extended"}


def test_simulator_outcome_fields_match_plan():
    user = generate_users(1, seed=0)[0]
    rng = random.Random(0)
    plan_block = {"task": "writing", "focus": 25}
    outcome = simulate_session(user, plan_block, "afternoon", rng)
    assert outcome.user_id == user.user_id
    assert outcome.task_type == "writing"
    assert outcome.time_of_day == "afternoon"
    assert outcome.recommended_focus == 25


# --- metrics ---------------------------------------------------------------

def _outcome(rec, actual, label, true=None):
    return SessionOutcome(
        user_id="u",
        task_type="coding",
        time_of_day="morning",
        recommended_focus=rec,
        actual_sustainable_focus=actual,
        outcome=label,
        true_focus=true if true is not None else actual,
    )


def test_completion_rate_fully_completed():
    outcomes = [_outcome(25, 25, "completed") for _ in range(5)]
    assert completion_rate(outcomes) == 1.0


def test_completion_rate_mixed():
    outcomes = [
        _outcome(25, 25, "completed"),
        _outcome(25, 12, "interrupted"),
        _outcome(25, 35, "extended"),
        _outcome(25, 5, "abandoned"),
    ]
    assert completion_rate(outcomes) == 0.5


def test_mean_absolute_prediction_error():
    outcomes = [
        _outcome(25, 0, "completed", true=30),  # |25-30| = 5
        _outcome(40, 0, "completed", true=30),  # |40-30| = 10
    ]
    assert mean_absolute_prediction_error(outcomes) == 7.5


def test_adherence_rate_strict():
    outcomes = [
        _outcome(25, 25, "completed"),  # ratio 0
        _outcome(25, 30, "extended"),   # ratio 0.2 -> outside default 0.15
    ]
    assert adherence_rate(outcomes, tolerance=0.15) == 0.5


def test_interruption_rate_counts_abandoned_too():
    outcomes = [
        _outcome(25, 12, "interrupted"),
        _outcome(25, 5, "abandoned"),
        _outcome(25, 25, "completed"),
    ]
    assert abs(interruption_rate(outcomes) - 2 / 3) < 1e-9


def test_average_productive_minutes():
    outcomes = [
        _outcome(25, 20, "completed"),
        _outcome(25, 30, "extended"),
        _outcome(25, 40, "extended"),
    ]
    assert average_productive_minutes(outcomes) == 30.0


def test_all_metrics_returns_full_dict():
    outcomes = [_outcome(25, 25, "completed")]
    metrics = all_metrics(outcomes)
    assert "n_sessions" in metrics
    assert "completion_rate" in metrics
    assert "mean_absolute_prediction_error" in metrics
    assert "adherence_rate" in metrics
    assert "interruption_rate" in metrics
    assert "average_productive_minutes" in metrics


def test_metrics_handle_empty_input():
    assert completion_rate([]) == 0.0
    assert mean_absolute_prediction_error([]) == 0.0
    assert adherence_rate([]) == 0.0
    assert interruption_rate([]) == 0.0
    assert average_productive_minutes([]) == 0.0
