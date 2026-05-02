"""
Quantitative metrics for evaluating planners.

Each function takes a list of SessionOutcome and returns a single number.
These are the §8.1 metrics from the proposal:

- completion_rate: fraction of sessions that completed (or extended)
- mean_absolute_prediction_error: how wrong was the recommended focus vs
  the user's true capacity (THIS IS THE HEADLINE METRIC -- it's the
  cleanest measure of personalization quality)
- adherence_rate: fraction of sessions where actual_focus is within
  +/-15% of recommended
- interruption_rate: fraction of sessions that ended in 'interrupted' or
  'abandoned'
- average_productive_minutes: mean of actual_sustainable_focus across all
  sessions
"""

from __future__ import annotations

from statistics import mean
from typing import Any

from evaluation.simulator import (
    SessionOutcome,
    absolute_prediction_error,
    is_completion_success,
)


def completion_rate(outcomes: list[SessionOutcome]) -> float:
    if not outcomes:
        return 0.0
    return sum(1 for o in outcomes if is_completion_success(o)) / len(outcomes)


def mean_absolute_prediction_error(outcomes: list[SessionOutcome]) -> float:
    if not outcomes:
        return 0.0
    return mean(absolute_prediction_error(o) for o in outcomes)


def adherence_rate(
    outcomes: list[SessionOutcome],
    tolerance: float = 0.15,
) -> float:
    """How often did actual focus fall within +/-tolerance of recommended?"""
    if not outcomes:
        return 0.0
    matched = 0
    for o in outcomes:
        if o.recommended_focus <= 0:
            continue
        ratio = abs(o.actual_sustainable_focus - o.recommended_focus) / o.recommended_focus
        if ratio <= tolerance:
            matched += 1
    return matched / len(outcomes)


def interruption_rate(outcomes: list[SessionOutcome]) -> float:
    if not outcomes:
        return 0.0
    return sum(
        1 for o in outcomes
        if o.outcome in {"interrupted", "abandoned"}
    ) / len(outcomes)


def average_productive_minutes(outcomes: list[SessionOutcome]) -> float:
    if not outcomes:
        return 0.0
    return mean(o.actual_sustainable_focus for o in outcomes)


def all_metrics(outcomes: list[SessionOutcome]) -> dict[str, Any]:
    return {
        "n_sessions": len(outcomes),
        "completion_rate": round(completion_rate(outcomes), 4),
        "mean_absolute_prediction_error": round(
            mean_absolute_prediction_error(outcomes), 2
        ),
        "adherence_rate": round(adherence_rate(outcomes), 4),
        "interruption_rate": round(interruption_rate(outcomes), 4),
        "average_productive_minutes": round(average_productive_minutes(outcomes), 2),
    }
