"""
Simulator: produces realistic outcomes for a (plan, user) pair.

Logic:
- Take the *first* block of the plan (we only simulate the first block;
  the rest of the plan would be replanned in a real flow).
- The user has a noisy "true sustainable focus" for that (task, time) combo.
- If the recommended focus <= true focus by a comfortable margin, the user
  completes the block (or might extend it).
- If the recommendation overshoots, the block is interrupted (or abandoned
  if the gap is large).
- An interruption_prob random check can also derail an otherwise-good plan.

The simulator returns the same fields the real `append_session_log` accepts,
so it can drive both evaluation and writing sample data into user_sessions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from evaluation.synthetic_users import SimulatedUser


@dataclass
class SessionOutcome:
    user_id: str
    task_type: str
    time_of_day: str
    recommended_focus: int
    actual_sustainable_focus: int
    outcome: str  # one of completed, extended, interrupted, abandoned
    true_focus: float
    notes: str = ""


def simulate_session(
    user: SimulatedUser,
    plan_block: dict[str, Any],
    time_of_day: str,
    rng: random.Random,
) -> SessionOutcome:
    """
    Simulate executing `plan_block` for `user` at `time_of_day`.

    Returns a SessionOutcome with the actual sustainable focus and an
    outcome label.
    """
    task_type = plan_block.get("task", "coding")
    recommended = int(plan_block.get("focus", 25))

    # Sample the user's *actual* sustainable focus for this session: hidden
    # mean + Gaussian noise.
    true_focus_mean = user.true_focus(task_type, time_of_day)
    actual = max(5.0, rng.gauss(true_focus_mean, user.noise_sd))

    # Random interruption (hardware fails, doorbell rings, etc.) trims the
    # session regardless of the user's capacity.
    if rng.random() < user.interruption_prob:
        actual = min(actual, recommended * rng.uniform(0.4, 0.9))
        outcome = "interrupted"
        return SessionOutcome(
            user_id=user.user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            recommended_focus=recommended,
            actual_sustainable_focus=int(round(actual)),
            outcome=outcome,
            true_focus=true_focus_mean,
        )

    # Compare recommended vs sampled actual.
    overshoot_minutes = recommended - actual
    if overshoot_minutes <= -10:
        # User had way more capacity than the recommendation -- they
        # extend.
        actual = recommended + rng.uniform(5, 15)
        outcome = "extended"
    elif overshoot_minutes <= 5:
        # Recommendation was within a comfortable range.
        actual = recommended
        outcome = "completed"
    elif overshoot_minutes <= 15:
        # Mild overshoot -- user got interrupted before the block ended.
        outcome = "interrupted"
    else:
        # Big overshoot -- user gives up.
        outcome = "abandoned"

    return SessionOutcome(
        user_id=user.user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        recommended_focus=recommended,
        actual_sustainable_focus=int(round(actual)),
        outcome=outcome,
        true_focus=true_focus_mean,
    )


def is_completion_success(outcome: SessionOutcome) -> bool:
    """Did the user successfully execute the recommended block?"""
    return outcome.outcome in {"completed", "extended"}


def absolute_prediction_error(outcome: SessionOutcome) -> float:
    """How far off was the recommendation from the user's true capacity?"""
    return abs(outcome.recommended_focus - outcome.true_focus)
