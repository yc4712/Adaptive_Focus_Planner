"""
Synthetic user generator for the evaluation harness.

Each user has a hidden ground-truth profile -- the focus length they can
actually sustain for each (task_type, work_block_position) combination --
plus some Gaussian noise. The simulator (in simulator.py) consumes a
generated plan + this hidden profile and produces an outcome.

This is the only place the ground truth lives. Planners only ever see the
*observed* behavior (last outcome, actual sustainable focus); they never
get to see the hidden profile directly.

Note: the work_block_position values are now (first, middle, late, night)
instead of (morning, afternoon, evening). This matches the data-collection
form: not all users work in the morning, but every user has a *first*
focus session of their day.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from utils import TASK_TYPES, WORK_BLOCK_POSITIONS

# Re-export under the legacy name so callers like evaluation/replay.py
# can keep using `TIMES_OF_DAY`. Done as an explicit assignment rather
# than `from X import Y as Z` because some import-organizers strip
# unused-looking aliases.
TIMES_OF_DAY = WORK_BLOCK_POSITIONS

__all__ = ["TASK_TYPES", "TIMES_OF_DAY", "WORK_BLOCK_POSITIONS",
           "USER_ARCHETYPES", "SimulatedUser", "generate_users"]


# Population priors. Each archetype below describes a *kind* of user; the
# generator perturbs these to make individual users.
USER_ARCHETYPES: tuple[dict[str, Any], ...] = (
    {
        "name": "early_deep_worker",
        "task_focus_minutes": {
            "coding":  {"first": 55, "middle": 40, "late": 30, "night": 20},
            "writing": {"first": 50, "middle": 35, "late": 25, "night": 20},
            "reading": {"first": 35, "middle": 30, "late": 25, "night": 20},
            "admin":   {"first": 25, "middle": 30, "late": 25, "night": 20},
        },
        "noise_sd": 6.0,
        "interruption_prob": 0.10,
    },
    {
        "name": "midday_steady",
        "task_focus_minutes": {
            "coding":  {"first": 35, "middle": 50, "late": 35, "night": 25},
            "writing": {"first": 30, "middle": 45, "late": 30, "night": 25},
            "reading": {"first": 30, "middle": 40, "late": 25, "night": 20},
            "admin":   {"first": 25, "middle": 30, "late": 25, "night": 20},
        },
        "noise_sd": 5.0,
        "interruption_prob": 0.15,
    },
    {
        "name": "low_capacity",
        "task_focus_minutes": {
            "coding":  {"first": 30, "middle": 25, "late": 20, "night": 15},
            "writing": {"first": 25, "middle": 25, "late": 20, "night": 15},
            "reading": {"first": 25, "middle": 20, "late": 20, "night": 15},
            "admin":   {"first": 20, "middle": 20, "late": 20, "night": 15},
        },
        "noise_sd": 4.0,
        "interruption_prob": 0.25,
    },
    {
        "name": "night_owl",
        "task_focus_minutes": {
            "coding":  {"first": 20, "middle": 35, "late": 45, "night": 55},
            "writing": {"first": 20, "middle": 30, "late": 40, "night": 50},
            "reading": {"first": 20, "middle": 30, "late": 35, "night": 40},
            "admin":   {"first": 15, "middle": 25, "late": 25, "night": 30},
        },
        "noise_sd": 7.0,
        "interruption_prob": 0.18,
    },
    {
        "name": "high_capacity_uniform",
        "task_focus_minutes": {
            "coding":  {"first": 50, "middle": 50, "late": 45, "night": 40},
            "writing": {"first": 45, "middle": 45, "late": 40, "night": 35},
            "reading": {"first": 35, "middle": 35, "late": 30, "night": 25},
            "admin":   {"first": 30, "middle": 30, "late": 25, "night": 25},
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