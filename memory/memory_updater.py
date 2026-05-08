"""
Memory updater.

Two responsibilities:
  - append_session_log: write a single session record to the session log
  - update_structured_memory: aggregate the log into per-user memory

Aggregation details:
  1. *Recency weighting* via exponential decay (half-life = HALF_LIFE_DAYS).
     A 2-week-old session counts half as much as today's.
  2. *Outcome weighting* -- 'interrupted' and 'abandoned' are not discarded;
     they pull the estimate down at half weight, since they're real evidence
     the user couldn't sustain that long.
  3. *Conservative point estimate*. The headline value stored per
     (user, task, time) cell is `mean - SAFETY_K * std` (clipped to a
     floor), not the raw mean. This is the fix for the bug the eval
     harness surfaced: recommending the mean made roughly half of
     sessions overshoot the user's actual capacity that day, since the
     user's actual focus fluctuates around the mean. A conservative
     point estimate is far better as a recommendation than the mean,
     because the cost of overshooting (interruption / abandonment) is
     larger than the cost of undershooting (extension / mild boredom).
  4. *Both stats stored*. The full mean and std (and weighted N) are
     also stored under <task>_<time>_stats so callers that want to use
     a different point estimate can.
  5. Robust to missing data -- works fine with no timestamps (treats all
     sessions as 'today') so existing data files keep working.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils import load_json, save_json


# Tunables. Pulled to module-level so they can be patched in tests.
HALF_LIFE_DAYS = 14.0
SAFETY_K = 0.5            # how many std-devs below the mean we recommend
MIN_RECOMMENDATION = 15   # never recommend less than this many minutes
MIN_BREAK_RECOMMENDATION = 5  # never recommend less than 5 minutes of break
OUTCOME_WEIGHTS: dict[str, float] = {
    "completed":   1.0,
    "extended":    1.0,
    "interrupted": 0.5,
    "abandoned":   0.5,
}
MIN_TOTAL_WEIGHT = 0.5    # ignore (user, key) cells with too little evidence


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


def _weighted_mean_std(values_weights: list[tuple[float, float]]) -> tuple[float, float]:
    """Return (weighted mean, weighted std) for a list of (value, weight) pairs.

    Uses the *biased* weighted std (population formula) -- we don't try to
    correct for sample size, since the weights are already a soft sample
    count and small-N corrections would introduce more noise than they fix.
    """
    total_weight = sum(w for _, w in values_weights)
    if total_weight <= 0:
        return 0.0, 0.0
    mean = sum(v * w for v, w in values_weights) / total_weight
    variance = sum(w * (v - mean) ** 2 for v, w in values_weights) / total_weight
    return mean, math.sqrt(max(variance, 0.0))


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
    urgency: int | None = None,
    break_minutes_before: int | None = None,
    same_day_as_previous: bool = False,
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
        "break_minutes_before": int(break_minutes_before) if break_minutes_before is not None else None,
        "same_day_as_previous": bool(same_day_as_previous),
    }
    if difficulty is not None:
        record["difficulty"] = int(difficulty)
    if urgency is not None:
        record["urgency"] = int(urgency)
    if break_minutes_before is not None:
        record["break_minutes_before"] = int(break_minutes_before)
        record["same_day_as_previous"] = bool(same_day_as_previous)
    logs.append(record)
    save_json(session_log_path, logs)
    return record


def update_structured_memory(
    memory_path: Path,
    session_log_path: Path,
    now: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Aggregate session logs into per-user memory.

    Output schema:
        {
          user_id: {
            "<task>_<time_of_day>":         int,    # conservative estimate
            "<task>_<time_of_day>_stats":   {       # full distribution
                "mean":  float,
                "std":   float,
                "n_eff": float                       # weighted N
            },
          }
        }

    The bare `<task>_<time_of_day>` key is what callers like
    get_memory_focus() use directly as a focus recommendation. It is
    NOT the mean -- it's mean minus SAFETY_K * std, clipped to
    MIN_RECOMMENDATION.
    """
    logs: list[dict[str, Any]] = load_json(session_log_path, [])
    now = now or datetime.now(timezone.utc)

    grouped: defaultdict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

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
        grouped[key].append((float(actual), weight))

    # Build memory from scratch -- avoids stale entries when sessions get
    # removed or reclassified.
    memory: dict[str, dict[str, Any]] = {}
    for (user_id, key), entries in grouped.items():
        total_weight = sum(w for _, w in entries)
        if total_weight < MIN_TOTAL_WEIGHT:
            continue
        mean, std = _weighted_mean_std(entries)
        conservative = max(MIN_RECOMMENDATION, int(round(mean - SAFETY_K * std)))

        memory.setdefault(user_id, {})
        memory[user_id][key] = conservative
        memory[user_id][f"{key}_stats"] = {
            "mean":  round(mean, 1),
            "std":   round(std, 2),
            "n_eff": round(total_weight, 2),
        }
    # Second aggregation: within-day break length per (user, task_time).
    # Mirrors the focus aggregation but reads `break_minutes_before` and
    # only counts records where `same_day_as_previous` is true. The point
    # estimate is the conservative *upper* (mean + SAFETY_K * std) -- the
    # cost of recommending too short a break (next session crashes) is
    # bigger than recommending a slightly long one.
    break_grouped: defaultdict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for log in logs:
        if not log.get("same_day_as_previous"):
            continue
        gap = log.get("break_minutes_before")
        if gap is None or gap < 0:
            continue
        # Use the OUTCOME of the *current* session as a proxy for whether
        # the prior break was sufficient: completed/extended -> the break
        # worked; interrupted/abandoned could mean the user wasn't ready,
        # so down-weight (but still keep -- they happen).
        outcome = log.get("outcome", "completed")
        outcome_weight = OUTCOME_WEIGHTS.get(outcome)
        if outcome_weight is None or outcome_weight <= 0:
            continue
        user_id = log.get("user_id")
        task_type = log.get("task_type")
        time_of_day = log.get("time_of_day")
        if not (user_id and task_type and time_of_day):
            continue
        recency = _recency_weight(log.get("timestamp"), now=now)
        weight = outcome_weight * recency
        bk = (user_id, f"{task_type}_{time_of_day}")
        break_grouped[bk].append((float(gap), weight))
 
    for (user_id, key), entries in break_grouped.items():
        total_weight = sum(w for _, w in entries)
        if total_weight < MIN_TOTAL_WEIGHT:
            continue
        mean, std = _weighted_mean_std(entries)
        # Recommend mean + SAFETY_K * std, floored at MIN_BREAK. Erring
        # long is safer than erring short here.
        recommend = max(MIN_BREAK_RECOMMENDATION, int(round(mean + SAFETY_K * std)))
        memory.setdefault(user_id, {})
        memory[user_id][f"{key}_break"] = recommend
        memory[user_id][f"{key}_break_stats"] = {
            "mean":  round(mean, 1),
            "std":   round(std, 2),
            "n_eff": round(total_weight, 2),
        }
 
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
    Total weighted number of sessions backing a (user, task, time) cell.
    Useful for confidence-aware UI.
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
