"""
Memory updater.

Two responsibilities:
  - append_session_log: write a single session record to the session log
  - update_structured_memory: aggregate the log into per-user memory

The aggregation is more sophisticated than a plain mean:
  1. *Recency weighting* via exponential decay (half-life = HALF_LIFE_DAYS).
     A 2-week-old session counts half as much as today's; a month-old
     session counts a quarter.
  2. *Outcome weighting* -- 'interrupted' and 'abandoned' aren't discarded;
     they pull the estimate down at half weight, since they're real
     evidence the user couldn't sustain that long.
  3. *Robust to missing data* -- works fine with no timestamps (treats
     all sessions as 'today') so existing data files keep working.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils import load_json, save_json

# Tunables. Pulled to module-level so they can be patched in tests.
HALF_LIFE_DAYS = 14.0
OUTCOME_WEIGHTS: dict[str, float] = {
    "completed":   1.0,
    "extended":    1.0,
    "interrupted": 0.5,
    "abandoned":   0.5,
}
MIN_TOTAL_WEIGHT = 0.5  # ignore (user, key) cells with too little evidence


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _recency_weight(timestamp_iso: str | None, now: datetime | None = None) -> float:
    """Exponential decay weight for a single session.

    Missing/unparseable timestamps get weight 1.0 (treated as 'recent').
    """
    if not timestamp_iso:
        return 1.0
    try:
        ts = datetime.fromisoformat(timestamp_iso)
    except (ValueError, TypeError):
        return 1.0
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
    return 0.5 ** (age_days / HALF_LIFE_DAYS)


def append_session_log(
    session_log_path: Path,
    user_id: str,
    task_type: str,
    time_of_day: str,
    recommended_focus: int,
    actual_sustainable_focus: int,
    outcome: str,
    notes: str = "",
    difficulty: int | None = None,
) -> dict[str, Any]:
    """Append a session record to the log."""
    logs = load_json(session_log_path, [])
    record: dict[str, Any] = {
        "timestamp": _now_iso(),
        "user_id": user_id,
        "task_type": task_type,
        "time_of_day": time_of_day,
        "recommended_focus": int(recommended_focus),
        "actual_sustainable_focus": int(actual_sustainable_focus),
        "outcome": outcome,
        "notes": notes,
    }
    if difficulty is not None:
        record["difficulty"] = int(difficulty)
    logs.append(record)
    save_json(session_log_path, logs)
    return record


def update_structured_memory(
    memory_path: Path,
    session_log_path: Path,
    now: datetime | None = None,
) -> dict[str, dict[str, int]]:
    """
    Aggregate session logs into per-user memory.

    Output shape (preserves existing schema):
        {
          user_id: {
            "{task}_{time_of_day}": int  # weighted-mean focus minutes
          }
        }
    """
    logs: list[dict[str, Any]] = load_json(session_log_path, [])
    now = now or datetime.now(timezone.utc)

    # (user, key) -> list of (focus_minutes, weight)
    grouped: defaultdict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)

    for log in logs:
        outcome = log.get("outcome", "completed")
        outcome_weight = OUTCOME_WEIGHTS.get(outcome)
        if outcome_weight is None or outcome_weight <= 0:
            continue

        user_id = log.get("user_id")
        task_type = log.get("task_type")
        time_of_day = log.get("time_of_day")
        actual = log.get("actual_sustainable_focus")
        if not (user_id and task_type and time_of_day and actual is not None):
            continue

        recency = _recency_weight(log.get("timestamp"), now=now)
        weight = outcome_weight * recency

        key = (user_id, f"{task_type}_{time_of_day}")
        grouped[key].append((int(actual), weight))

    # Build memory from scratch -- avoids stale entries when sessions get
    # removed or reclassified.
    memory: dict[str, dict[str, int]] = {}
    for (user_id, key), entries in grouped.items():
        total_weight = sum(w for _, w in entries)
        if total_weight < MIN_TOTAL_WEIGHT:
            continue
        weighted_sum = sum(value * w for value, w in entries)
        memory.setdefault(user_id, {})
        memory[user_id][key] = int(round(weighted_sum / total_weight))

    save_json(memory_path, memory)
    return memory


def memory_evidence_count(
    session_log_path: Path,
    user_id: str,
    task_type: str,
    time_of_day: str,
    now: datetime | None = None,
) -> float:
    """
    Total *weighted* number of sessions backing a (user, task, time) cell.
    Useful for confidence-aware UI ("we have 3.4 weighted sessions for you
    on coding mornings"). Returns 0.0 if no evidence.
    """
    logs: list[dict[str, Any]] = load_json(session_log_path, [])
    now = now or datetime.now(timezone.utc)
    total = 0.0
    for log in logs:
        if (
            log.get("user_id") == user_id
            and log.get("task_type") == task_type
            and log.get("time_of_day") == time_of_day
        ):
            outcome_weight = OUTCOME_WEIGHTS.get(log.get("outcome", "completed"), 0.0)
            if outcome_weight > 0:
                total += outcome_weight * _recency_weight(log.get("timestamp"), now=now)
    return total
