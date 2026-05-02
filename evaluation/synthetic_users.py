"""
Synthetic user generator for the evaluation harness.

Each user has a hidden ground-truth profile -- the focus length they can
actually sustain for each (task_type, time_of_day) combination -- plus
some Gaussian noise. The simulator (in simulator.py) consumes a generated
plan + this hidden profile and produces an outcome.

This is the only place the ground truth lives. Planners only ever see the
*observed* behavior (last outcome, actual sustainable focus); they never
get to see the hidden profile directly. That's what makes
focus-block prediction error a defensible metric.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

TASK_TYPES = ("coding", "writing", "reading", "admin")
TIMES_OF_DAY = ("morning", "afternoon", "evening")


# Population priors. Each archetype below describes a *kind* of user; the
# generator perturbs these to make individual users.
USER_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "name": "morning_deep_worker",
        "task_focus_minutes": {
            "coding":  {"morning": 55, "afternoon": 35, "evening": 25},
            "writing": {"morning": 50, "afternoon": 30, "evening": 25},
            "reading": {"morning": 35, "afternoon": 30, "evening": 30},
            "admin":   {"morning": 25, "afternoon": 30, "evening": 25},
        },
        "noise_sd": 6.0,
        "interruption_prob": 0.10,
    },
    {
        "name": "afternoon_steady",
        "task_focus_minutes": {
            "coding":  {"morning": 35, "afternoon": 50, "evening": 35},
            "writing": {"morning": 30, "afternoon": 45, "evening": 30},
            "reading": {"morning": 30, "afternoon": 40, "evening": 25},
            "admin":   {"morning": 25, "afternoon": 30, "evening": 25},
        },
        "noise_sd": 5.0,
        "interruption_prob": 0.15,
    },
    {
        "name": "low_capacity",
        "task_focus_minutes": {
            "coding":  {"morning": 30, "afternoon": 25, "evening": 20},
            "writing": {"morning": 25, "afternoon": 25, "evening": 20},
            "reading": {"morning": 25, "afternoon": 20, "evening": 20},
            "admin":   {"morning": 20, "afternoon": 20, "evening": 20},
        },
        "noise_sd": 4.0,
        "interruption_prob": 0.25,
    },
    {
        "name": "evening_owl",
        "task_focus_minutes": {
            "coding":  {"morning": 25, "afternoon": 35, "evening": 55},
            "writing": {"morning": 25, "afternoon": 30, "evening": 50},
            "reading": {"morning": 25, "afternoon": 30, "evening": 40},
            "admin":   {"morning": 20, "afternoon": 25, "evening": 30},
        },
        "noise_sd": 7.0,
        "interruption_prob": 0.18,
    },
    {
        "name": "high_capacity_uniform",
        "task_focus_minutes": {
            "coding":  {"morning": 50, "afternoon": 50, "evening": 45},
            "writing": {"morning": 45, "afternoon": 45, "evening": 40},
            "reading": {"morning": 35, "afternoon": 35, "evening": 30},
            "admin":   {"morning": 30, "afternoon": 30, "evening": 25},
        },
        "noise_sd": 4.0,
        "interruption_prob": 0.10,
    },
)


@dataclass
class SimulatedUser:
    user_id: str
    archetype: str
    # focus_minutes[task_type][time_of_day] -> float
    focus_minutes: dict[str, dict[str, float]]
    noise_sd: float
    interruption_prob: float

    def true_focus(self, task_type: str, time_of_day: str) -> float:
        return self.focus_minutes.get(task_type, {}).get(time_of_day, 25.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "archetype": self.archetype,
            "focus_minutes": self.focus_minutes,
            "noise_sd": self.noise_sd,
            "interruption_prob": self.interruption_prob,
        }


def generate_users(n: int, seed: int = 0) -> list[SimulatedUser]:
    """
    Build `n` simulated users. Cycles through the archetypes and perturbs
    each one's focus minutes by uniform noise (-5..+5 minutes per cell).
    """
    rng = random.Random(seed)
    users: list[SimulatedUser] = []
    for i in range(n):
        archetype = USER_ARCHETYPES[i % len(USER_ARCHETYPES)]
        # Perturb focus minutes per cell.
        focus_minutes = {
            task: {
                tod: max(10.0, base + rng.uniform(-5.0, 5.0))
                for tod, base in by_time.items()
            }
            for task, by_time in archetype["task_focus_minutes"].items()
        }
        users.append(
            SimulatedUser(
                user_id=f"sim_{archetype['name']}_{i:02d}",
                archetype=archetype["name"],
                focus_minutes=focus_minutes,
                noise_sd=archetype["noise_sd"],
                interruption_prob=archetype["interruption_prob"],
            )
        )
    return users
