"""Tests for evaluation.real_derived_users."""

import json
from pathlib import Path

from evaluation.real_derived_users import (
    _fill_focus_minutes,
    _interruption_rate,
    _per_cell_means,
    _population_modifiers,
    _within_cell_sd,
    build_users_from_real_data,
)


def _session(user, task, tod, focus, outcome="completed"):
    return {
        "user_id": user,
        "task_type": task,
        "time_of_day": tod,
        "actual_sustainable_focus": focus,
        "outcome": outcome,
        "energy": 4,
        "difficulty": 3,
        "urgency": 2,
        "timestamp": "2026-04-01T09:00:00+00:00",
    }


# --- per-cell means --------------------------------------------------------

def test_per_cell_means_simple_average():
    sessions = [
        _session("u1", "coding", "first", 40),
        _session("u1", "coding", "first", 50),
    ]
    cell_means, all_values = _per_cell_means(sessions)
    assert cell_means[("coding", "first")] == 45.0
    assert all_values == [40.0, 50.0]


def test_per_cell_means_weights_interrupted_at_half():
    """Interrupted sessions should pull the cell mean down at half weight."""
    sessions = [
        _session("u1", "coding", "first", 60, "completed"),
        _session("u1", "coding", "first", 30, "interrupted"),
    ]
    cell_means, _ = _per_cell_means(sessions)
    # weighted = (60*1 + 30*0.5) / 1.5 = 75/1.5 = 50
    assert cell_means[("coding", "first")] == 50.0


def test_per_cell_means_drops_unknown_outcome():
    sessions = [
        _session("u1", "coding", "first", 40, "completed"),
        _session("u1", "coding", "first", 200, "weird_outcome"),
    ]
    cell_means, _ = _per_cell_means(sessions)
    assert cell_means[("coding", "first")] == 40.0


# --- population modifiers --------------------------------------------------

def test_population_modifiers_single_user_uniform():
    """One user, all cells equal to their overall mean -> all modifiers 1.0"""
    user_means = [{("coding", "first"): 30, ("writing", "first"): 30}]
    mods = _population_modifiers(user_means)
    assert mods[("coding", "first")] == 1.0
    assert mods[("writing", "first")] == 1.0


def test_population_modifiers_capture_relative_strength():
    """If users consistently focus longer in 'first' than 'late',
    the modifier for 'first' should be > 1.0 and 'late' should be < 1.0."""
    user_means = [
        {("coding", "first"): 60, ("coding", "late"): 30},  # avg 45 -> first 1.33, late 0.67
        {("coding", "first"): 80, ("coding", "late"): 40},  # avg 60 -> first 1.33, late 0.67
    ]
    mods = _population_modifiers(user_means)
    assert mods[("coding", "first")] > mods[("coding", "late")]
    assert mods[("coding", "first")] > 1.0
    assert mods[("coding", "late")] < 1.0


# --- focus minutes filling -------------------------------------------------

def test_fill_focus_minutes_uses_real_value_when_available():
    user_means = {("coding", "first"): 50}
    out = _fill_focus_minutes(user_means, 40, {})
    assert out["coding"]["first"] == 50


def test_fill_focus_minutes_uses_modifier_when_cell_missing():
    """Missing cell should use user_overall * population_modifier."""
    user_means = {("coding", "first"): 60}  # we have this
    pop_mods = {("writing", "late"): 0.8}  # but not writing_late
    out = _fill_focus_minutes(user_means, user_overall_mean=50,
                              population_modifiers=pop_mods)
    assert out["coding"]["first"] == 60        # actual data
    assert out["writing"]["late"] == 50 * 0.8  # filled by modifier


def test_fill_focus_minutes_floor_at_10():
    """Don't allow simulated capacities below 10 minutes."""
    out = _fill_focus_minutes({}, user_overall_mean=5, population_modifiers={})
    for task in out:
        for value in out[task].values():
            assert value >= 10.0


def test_fill_focus_minutes_covers_every_cell():
    """Output map should have every (task, time) combination."""
    out = _fill_focus_minutes({}, 30, {})
    for task in ("coding", "writing", "reading", "admin"):
        for tod in ("first", "middle", "late", "night"):
            assert tod in out[task]


# --- noise / interruption estimation ---------------------------------------

def test_within_cell_sd_falls_back_when_no_pairs():
    """A user with no cell having >=2 sessions falls back to default."""
    sessions = [
        _session("u1", "coding", "first", 30),
        _session("u1", "writing", "late", 50),  # different cell
    ]
    sd = _within_cell_sd(sessions)
    assert sd == 6.0  # DEFAULT_NOISE_SD


def test_within_cell_sd_uses_pooled_within_cell_variance():
    """When cells have repeats, use their std dev."""
    sessions = [
        _session("u1", "coding", "first", 30),
        _session("u1", "coding", "first", 50),  # within-cell sd ~14
    ]
    sd = _within_cell_sd(sessions)
    assert sd > 6.0  # higher than default


def test_interruption_rate_floor():
    """Even a perfect user gets a nonzero floor so the simulator
    isn't deterministic."""
    sessions = [
        _session("u1", "coding", "first", 30, "completed"),
        _session("u1", "coding", "first", 30, "completed"),
    ]
    assert _interruption_rate(sessions) >= 0.05


def test_interruption_rate_real_rate():
    sessions = [
        _session("u1", "c", "first", 30, "completed"),
        _session("u1", "c", "first", 30, "interrupted"),
        _session("u1", "c", "first", 30, "interrupted"),
        _session("u1", "c", "first", 30, "abandoned"),
    ]
    assert _interruption_rate(sessions) == 0.75


# --- end-to-end ------------------------------------------------------------

def test_build_users_from_real_data_filters_outliers(tmp_path: Path):
    payload = [
        _session("u1", "coding", "first", 40),
        _session("u1", "coding", "first", 50),
        # outlier
        {**_session("u1", "coding", "first", 800), "is_duration_outlier": True},
    ]
    p = tmp_path / "sessions.json"
    p.write_text(json.dumps(payload))
    users = build_users_from_real_data(p, drop_outliers=True)
    assert len(users) == 1
    user = users[0]
    # No focus value should reflect the 800 outlier
    for cells in user.focus_minutes.values():
        for value in cells.values():
            assert value < 100


def test_build_users_skips_low_session_users(tmp_path: Path):
    """Users with fewer than min_sessions_per_user get dropped."""
    payload = [
        _session("u1", "coding", "first", 30),
        _session("u2", "writing", "late", 30),
        _session("u2", "writing", "late", 40),
    ]
    p = tmp_path / "sessions.json"
    p.write_text(json.dumps(payload))
    users = build_users_from_real_data(p, min_sessions_per_user=2)
    assert {u.user_id for u in users} == {"real_u2"}


def test_build_users_drops_other_task_types(tmp_path: Path):
    """task_type='other' shouldn't pollute the population modifier calc."""
    payload = [
        _session("u1", "coding", "first", 30),
        _session("u1", "coding", "first", 40),
        {**_session("u1", "first", "first", 1000), "task_type": "other"},
    ]
    p = tmp_path / "sessions.json"
    p.write_text(json.dumps(payload))
    users = build_users_from_real_data(p)
    assert len(users) == 1
    for cells in users[0].focus_minutes.values():
        for v in cells.values():
            assert v < 200  # not influenced by the 1000-min "other" session
