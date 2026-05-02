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
        time_of_day="morning",
        recommended_focus=30,
        actual_sustainable_focus=45,
        outcome="completed",
    )
    assert "timestamp" in record
    # parseable
    datetime.fromisoformat(record["timestamp"])


def test_update_structured_memory_simple_average(tmp_path: Path):
    """Three completed sessions, all 'today' -> simple mean."""
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 40, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 50, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 45, "outcome": "completed"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    assert memory["u1"]["coding_morning"] == 45


def test_update_structured_memory_recency_pulls_toward_recent(tmp_path: Path):
    """An old session with high focus + a recent session with low focus
    should produce an estimate closer to the recent (low) value."""
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=4 * mu.HALF_LIFE_DAYS)  # ~16x lighter
    _write_logs(log, [
        {"timestamp": old.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 60, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 30, "outcome": "completed"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    # plain average would be 45; recency-weighted should be much closer to 30
    assert memory["u1"]["coding_morning"] < 35


def test_update_structured_memory_interrupted_counts_at_half_weight(tmp_path: Path):
    """Interrupted is evidence the user can't sustain the recommendation."""
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 50, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 20, "outcome": "interrupted"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    # weighted = (50*1.0 + 20*0.5) / (1.0+0.5) = 60 / 1.5 = 40
    assert memory["u1"]["coding_morning"] == 40


def test_update_structured_memory_drops_unknown_outcome(tmp_path: Path):
    """An unknown outcome shouldn't crash and shouldn't contribute."""
    mem = tmp_path / "memory.json"
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 100, "outcome": "weird"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 30, "outcome": "completed"},
    ])
    memory = update_structured_memory(mem, log, now=now)
    assert memory["u1"]["coding_morning"] == 30


def test_memory_evidence_count_reports_total_weight(tmp_path: Path):
    log = tmp_path / "sessions.json"
    now = datetime.now(timezone.utc)
    _write_logs(log, [
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 40, "outcome": "completed"},
        {"timestamp": now.isoformat(),
         "user_id": "u1", "task_type": "coding", "time_of_day": "morning",
         "actual_sustainable_focus": 30, "outcome": "interrupted"},
    ])
    weight = memory_evidence_count(log, "u1", "coding", "morning", now=now)
    # 1.0 (completed) + 0.5 (interrupted) = 1.5
    assert abs(weight - 1.5) < 0.01
