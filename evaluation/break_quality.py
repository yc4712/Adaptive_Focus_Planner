"""
Break-quality scoring for plans.

The standard finding from the recovery / vigilance literature, in
the simplest form: break length should scale with preceding focus
length, with longer breaks after high-difficulty work. We turn this
into a prescriptive range -- a set of "the break should be between
X and Y minutes given this focus length and difficulty" -- and score
plans by whether their breaks land inside the range.

Two ways to use this module:

1. *Structural sanity score* -- score_plan() / aggregate_break_quality()
   check whether a planner's breaks make sense relative to the focus
   lengths it itself recommends. Doesn't require ground truth.

2. *Prediction error against real data* -- break_prediction_error()
   compares a planner's recommended break to a real session's
   `break_minutes_before` field. Usable now that the data-collection
   form started capturing same-day session gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any


@dataclass(frozen=True)
class BreakRange:
    min_minutes: int
    max_minutes: int


def expected_break_range(
    focus_minutes: int,
    difficulty: int = 3,
    is_third_block: bool = False,
) -> BreakRange:
    """Return the prescriptive break range for a focus block.

    Based on:
    - Pomodoro (25/5, 50/10) -- well-known proportions
    - Long-session recovery: 50+ min focus typically deserves 10-15 min
      break for attention restoration
    - High difficulty (>= 4) adds ~5 minutes -- the cognitive load is
      higher and recovery takes longer
    - The third block in a short-horizon plan deserves ~5 extra minutes
      because two prior focus periods accumulate fatigue
    """
    f = max(0, int(focus_minutes))
    if f <= 25:
        lo, hi = 5, 10
    elif f <= 45:
        lo, hi = 5, 12
    elif f <= 60:
        lo, hi = 10, 18
    elif f <= 90:
        lo, hi = 12, 25
    elif f <= 120:
        lo, hi = 15, 35
    else:
        lo, hi = 20, 45

    if int(difficulty) >= 4:
        lo += 2
        hi += 5
    if is_third_block:
        lo += 2
        hi += 5

    # Cap at the schema upper bound (60 min) so we don't ever ask the LLM
    # for a break longer than the schema allows.
    return BreakRange(min_minutes=lo, max_minutes=min(60, hi))


def break_in_range(
    break_minutes: int,
    focus_minutes: int,
    difficulty: int = 3,
    is_third_block: bool = False,
) -> bool:
    """Is the planner's break within the prescriptive range?"""
    rng = expected_break_range(focus_minutes, difficulty, is_third_block)
    return rng.min_minutes <= int(break_minutes) <= rng.max_minutes


def break_deviation(
    break_minutes: int,
    focus_minutes: int,
    difficulty: int = 3,
    is_third_block: bool = False,
) -> int:
    """Minutes outside the prescriptive range, 0 if inside."""
    rng = expected_break_range(focus_minutes, difficulty, is_third_block)
    b = int(break_minutes)
    if b < rng.min_minutes:
        return rng.min_minutes - b
    if b > rng.max_minutes:
        return b - rng.max_minutes
    return 0


def score_plan(plan: list[dict], difficulty: int = 3) -> dict[str, float]:
    """Score a single 3-block plan's breaks against the prescriptive range.

    Returns a dict with:
      - break_in_range_rate: fraction of blocks whose break sits in range
      - mean_break_deviation: average minutes outside range across blocks
      - too_short_count / too_long_count: deviation counts (diagnostic)
    """
    if not plan:
        return {
            "break_in_range_rate": 0.0,
            "mean_break_deviation": 0.0,
            "too_short_count": 0,
            "too_long_count": 0,
        }

    in_range = 0
    deviations: list[int] = []
    too_short = 0
    too_long = 0
    for idx, block in enumerate(plan):
        focus = int(block.get("focus", 0))
        brk = int(block.get("break", 0))
        is_third = (idx == len(plan) - 1)
        rng = expected_break_range(focus, difficulty, is_third)
        if rng.min_minutes <= brk <= rng.max_minutes:
            in_range += 1
            deviations.append(0)
        elif brk < rng.min_minutes:
            too_short += 1
            deviations.append(rng.min_minutes - brk)
        else:
            too_long += 1
            deviations.append(brk - rng.max_minutes)

    return {
        "break_in_range_rate": round(in_range / len(plan), 4),
        "mean_break_deviation": round(mean(deviations), 2),
        "too_short_count": too_short,
        "too_long_count": too_long,
    }


def aggregate_break_quality(
    plan_scores: list[dict[str, float]],
) -> dict[str, float]:
    """Aggregate score_plan results across many plans."""
    if not plan_scores:
        return {
            "break_in_range_rate": 0.0,
            "mean_break_deviation": 0.0,
            "too_short_rate": 0.0,
            "too_long_rate": 0.0,
        }

    n = len(plan_scores)
    return {
        "break_in_range_rate": round(
            mean(s["break_in_range_rate"] for s in plan_scores), 4
        ),
        "mean_break_deviation": round(
            mean(s["mean_break_deviation"] for s in plan_scores), 2
        ),
        "too_short_rate": round(
            sum(s["too_short_count"] for s in plan_scores) / (n * 3), 4
        ),
        "too_long_rate": round(
            sum(s["too_long_count"] for s in plan_scores) / (n * 3), 4
        ),
    }


# -----------------------------------------------------------------------------
# Real-data break prediction error
# -----------------------------------------------------------------------------

def break_prediction_error(
    recommended_break: int,
    real_break: int,
) -> int:
    """|recommended - actual|, in minutes. Same shape as focus MAE."""
    return abs(int(recommended_break) - int(real_break))


def is_valid_real_break(
    break_minutes: Any,
    *,
    min_value: int = 0,
    max_value: int = 120,
) -> bool:
    """Sanity check on a `break_minutes_before` value from the survey.

    The collected break data has obvious garbage values (negative
    breaks from timestamp-ordering mistakes; 600+ minute breaks from
    overnight gaps the same_day_as_previous flag missed). Default
    valid range is 0-120 min -- breaks longer than 2 hours aren't
    really comparable to within-session breaks.
    """
    if break_minutes is None:
        return False
    try:
        b = int(break_minutes)
    except (TypeError, ValueError):
        return False
    return min_value <= b <= max_value
