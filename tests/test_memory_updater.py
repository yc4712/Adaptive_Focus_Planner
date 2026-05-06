import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import memory.memory_updater as mu
from memory.memory_updater import (
    _recency_weight,
    append_session_log,
    memory_evidence_count,
    update_structured_memory,
)


def _write_logs(path: Path, logs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(logs, f)


def test_recency_weight_recent_is_one():
    now = datetime.now(timezone.utc)
    weight = _recency_weight(now.isoformat(), now=now)
    assert abs(weight - 1.0) < 0.01


def test_recency_weight_halves_at_half_life():
    now = datetime.now(timezone.utc)
    halfway = (now - timedelta(days=mu.HALF_LIFE_DAYS)).isoformat()
    assert abs(_recency_weight(halfway, now=now) - 0.5) < 0.01


def test_recency_weight_missing_timestamp_is_one():
    """Backwards compatibility: existing logs without timestamps still count."""
    assert _recency_weight(None) == 1.0
    assert _recency_weight("") == 1.0


def test_append_session_log_includes_timestamp(tmp_path: Path):
    log_path = tmp_path / "sessions.json"
    record = append_session_log(
        session_log_path=log_path,
        user_id="u1",
        task_type="coding",
        time_of_day="first",
        recommended_focus=30,
        actual_sustainable_focus=45,
        outcome="completed",
    )
    assert "timestamp" in record
    # parseable
    datetime.fromisoformat(record["timestamp"])


def test_update_structured_memory_simple_average(tmp_path: Path):
    """Three completed sessions, all 'today' -> mean - 0.5*std (conservative).

    With values 40, 50, 45 -> mean=45, std=~4.08, conservative ~43.
    The bare key now stores the conservative recommendation; the full
    mean is available in the _stats subkey.
    """
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 40, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 50, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 45, "outcome": "completed"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    # Conservative recommendation should be below the mean of 45.
    assert memory["u1"]["coding_first"] < 45
    assert memory["u1"]["coding_first"] >= 40  # not absurdly low
    # Full stats also stored
    stats = memory["u1"]["coding_first_stats"]
    assert stats["mean"] == 45.0
    assert stats["std"] > 0


def test_update_structured_memory_recency_pulls_toward_recent(tmp_path: Path):
    """An old session with high focus + a recent session with low focus
    should produce an estimate closer to the recent (low) value."""
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=4 * mu.HALF_LIFE_DAYS)  # ~16x lighter
    _write_logs(log, [
        {"timestamp": old.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 60, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 30, "outcome": "completed"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    # plain average would be 45; recency-weighted should be much closer to 30
    assert memory["u1"]["coding_first"] < 35


def test_update_structured_memory_interrupted_counts_at_half_weight(tmp_path: Path):
    """Interrupted is evidence the user can't sustain the recommendation.

    With completed=50 (weight 1) + interrupted=20 (weight 0.5):
      weighted mean = (50*1 + 20*0.5) / 1.5 = 60/1.5 = 40
    The conservative estimate is below this mean.
    """
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 50, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 20, "outcome": "interrupted"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    # Mean is 40, conservative is meaningfully lower
    assert memory["u1"]["coding_first_stats"]["mean"] == 40.0
    assert memory["u1"]["coding_first"] < 40
    assert memory["u1"]["coding_first"] >= 15  # never below MIN_RECOMMENDATION


def test_update_structured_memory_drops_unknown_outcome(tmp_path: Path):
    """An unknown outcome shouldn't crash and shouldn't contribute."""
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 100, "outcome": "weird"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 30, "outcome": "completed"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    assert memory["u1"]["coding_first"] == 30


def test_memory_evidence_count_reports_total_weight(tmp_path: Path):
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 40, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": 30, "outcome": "interrupted"},
    ])
    weight = memory_evidence_count(log, "u1", "coding", "first", now=now)
    # 1.0 (completed) + 0.5 (interrupted) = 1.5
    assert abs(weight - 1.5) < 0.01


def test_recommendation_is_conservative_when_variance_is_high(tmp_path: Path):
    """Regression test for the apply_memory_to_plan bug.

    Old behavior: stored the mean, so recommending it caused ~50% of
    sessions to overshoot. New behavior: stored estimate is below the
    mean by SAFETY_K * std, so most sessions should NOT overshoot.
    """
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    # High variance: sessions of 20, 30, 40, 50, 60 (mean=40, std=14.14)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "first",
         "actual_sustainable_focus": v, "outcome": "completed"}
        for v in (20, 30, 40, 50, 60)
    ])
    memory = update_structured_memory(mem, log, now=now)
    recommended = memory["u1"]["coding_first"]
    mean = memory["u1"]["coding_first_stats"]["mean"]
    assert recommended < mean
    # And it should be meaningfully lower than the mean given the variance
    assert mean - recommended >= 5
