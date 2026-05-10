"""
Build SimulatedUser objects from real user session data.

The original ``synthetic_users.py`` invents five population archetypes
out of thin air. That's fine for ablating the planner's behavior, but
it tells us nothing about how the planner would perform on people who
look like our actual respondents. This module bridges the two: it
takes ``real_user_sessions.json`` and produces SimulatedUsers whose
hidden focus profiles match the real respondents' observed behavior.

The output objects are drop-in compatible with ``evaluation.simulator``
and ``evaluation.replay``, so all the existing metric machinery works.

Per real user:
  1. Compute per-(task, time_of_day) mean from their sessions, weighted
     by outcome (completed/extended at full weight, interrupted at half).
  2. For cells they never visited, fall back to a *user-pooled* default
     -- the user's overall mean scaled by a population-level
     (task, time) modifier learned from everyone else.
  3. Set ``noise_sd`` from their within-cell variance, with a floor
     so we don't end up with deterministic "users".
  4. Set ``interruption_prob`` from their actual real-data interruption
     rate, with a floor.

Users with too few sessions get filtered (they wouldn't give a stable
profile anyway -- and replaying against them is what the real-data eval
in ``run_real_evaluation.py`` already does directly).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from evaluation.synthetic_users import SimulatedUser
from utils import TASK_TYPES
from utils import WORK_BLOCK_POSITIONS as TIMES_OF_DAY

# ---- knobs ----------------------------------------------------------------

DEFAULT_NOISE_SD = 6.0           # used when a user has too little within-cell variance
MIN_NOISE_SD     = 3.0           # floor so simulated outcomes are never deterministic
DEFAULT_INTERRUPTION_PROB = 0.15 # used when a user has zero interruptions in their log
MIN_INTERRUPTION_PROB     = 0.05 # floor: nobody is perfectly steady
MIN_SESSIONS_PER_USER     = 2    # below this we skip the user

# Outcome weights when computing per-cell focus -- mirrors memory_updater.
OUTCOME_WEIGHTS: dict[str, float] = {
    "completed":   1.0,
    "extended":    1.0,
    "interrupted": 0.5,
    "abandoned":   0.5,
}

PLANNER_TASK_TYPES = set(TASK_TYPES)
PLANNER_TIMES = set(TIMES_OF_DAY)


# ---- loading + filtering --------------------------------------------------

def _load_real_sessions(
    path: Path,
    drop_outliers: bool = True,
) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        sessions = json.load(f)
    out = []
    for s in sessions:
        if drop_outliers and s.get("is_duration_outlier"):
            continue
        if s.get("task_type") not in PLANNER_TASK_TYPES:
            continue
        if s.get("time_of_day") not in PLANNER_TIMES:
            continue
        if s.get("actual_sustainable_focus") is None:
            continue
        out.append(s)
    return out


# ---- profile construction -------------------------------------------------

def _weighted_mean(values_weights: list[tuple[float, float]]) -> float:
    total_w = sum(w for _, w in values_weights)
    if total_w <= 0:
        return 0.0
    return sum(v * w for v, w in values_weights) / total_w


def _per_cell_means(
    sessions: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], float], list[float]]:
    """Return ``(cell_means, all_values)`` for one user's sessions."""
    grouped: defaultdict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for s in sessions:
        w = OUTCOME_WEIGHTS.get(s.get("outcome", "completed"), 0.0)
        if w <= 0:
            continue
        grouped[(s["task_type"], s["time_of_day"])].append(
            (float(s["actual_sustainable_focus"]), w)
        )
    cell_means = {k: _weighted_mean(vs) for k, vs in grouped.items() if vs}
    all_values = [
        float(s["actual_sustainable_focus"]) for s in sessions
        if s.get("actual_sustainable_focus") is not None
    ]
    return cell_means, all_values


def _population_modifiers(
    all_users_cell_means: list[dict[tuple[str, str], float]],
) -> dict[tuple[str, str], float]:
    """For each (task, time) cell, learn a multiplier relative to that
    user's overall mean. Lets us fill missing cells in a user-shaped way.

    Example: across all users, ``coding_first`` is 1.10x the user's
    overall mean, ``admin_night`` is 0.85x. So when a specific user is
    missing ``coding_first``, we predict their ``coding_first`` capacity
    as ``their_overall_mean * 1.10``.
    """
    modifiers_acc: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    for user_means in all_users_cell_means:
        if not user_means:
            continue
        user_overall = mean(user_means.values())
        if user_overall <= 0:
            continue
        for cell, value in user_means.items():
            modifiers_acc[cell].append(value / user_overall)

    return {
        cell: mean(values) for cell, values in modifiers_acc.items() if values
    }


def _fill_focus_minutes(
    user_means: dict[tuple[str, str], float],
    user_overall_mean: float,
    population_modifiers: dict[tuple[str, str], float],
) -> dict[str, dict[str, float]]:
    """Build a complete (task -> time -> minutes) map for one user.

    Uses the user's actual cell mean when available, otherwise their
    overall mean times the population modifier for that cell, otherwise
    just their overall mean as a last fallback.
    """
    out: dict[str, dict[str, float]] = {task: {} for task in TASK_TYPES}
    for task in TASK_TYPES:
        for tod in TIMES_OF_DAY:
            cell = (task, tod)
            if cell in user_means:
                value = user_means[cell]
            elif cell in population_modifiers:
                value = user_overall_mean * population_modifiers[cell]
            else:
                value = user_overall_mean
            out[task][tod] = max(10.0, value)
    return out


def _interruption_rate(sessions: list[dict[str, Any]]) -> float:
    if not sessions:
        return DEFAULT_INTERRUPTION_PROB
    bad = sum(1 for s in sessions if s.get("outcome") in {"interrupted", "abandoned"})
    rate = bad / len(sessions)
    return max(MIN_INTERRUPTION_PROB, rate)


def _within_cell_sd(sessions: list[dict[str, Any]]) -> float:
    """Estimate the user's session-to-session noise as the within-cell
    std dev (pooled across cells with >=2 sessions). Falls back to
    DEFAULT_NOISE_SD when no cell has enough sessions."""
    grouped: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    for s in sessions:
        grouped[(s["task_type"], s["time_of_day"])].append(
            float(s["actual_sustainable_focus"])
        )
    sds: list[float] = []
    for values in grouped.values():
        if len(values) >= 2:
            sds.append(stdev(values))
    if sds:
        return max(MIN_NOISE_SD, mean(sds))
    return DEFAULT_NOISE_SD


# ---- public entry point ---------------------------------------------------

def build_users_from_real_data(
    sessions_path: Path,
    drop_outliers: bool = True,
    min_sessions_per_user: int = MIN_SESSIONS_PER_USER,
) -> list[SimulatedUser]:
    """Load real sessions and produce a SimulatedUser per real user with
    enough sessions to support a stable profile."""
    sessions = _load_real_sessions(sessions_path, drop_outliers=drop_outliers)
    by_user: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sessions:
        by_user[s["user_id"]].append(s)

    # First pass: per-user cell means (used to learn population modifiers).
    per_user_means: dict[str, tuple[dict[tuple[str, str], float], list[float]]] = {}
    for user_id, user_sessions in by_user.items():
        if len(user_sessions) < min_sessions_per_user:
            continue
        per_user_means[user_id] = _per_cell_means(user_sessions)

    if not per_user_means:
        return []

    pop_modifiers = _population_modifiers(
        [m for m, _ in per_user_means.values()]
    )

    users: list[SimulatedUser] = []
    for user_id, (cell_means, all_values) in per_user_means.items():
        if not all_values:
            continue
        user_overall = mean(all_values)
        focus_minutes = _fill_focus_minutes(
            user_means=cell_means,
            user_overall_mean=user_overall,
            population_modifiers=pop_modifiers,
        )
        users.append(SimulatedUser(
            user_id=f"real_{user_id}",
            archetype=f"real_user_{user_id}",
            focus_minutes=focus_minutes,
            noise_sd=_within_cell_sd(by_user[user_id]),
            interruption_prob=_interruption_rate(by_user[user_id]),
        ))

    return users
