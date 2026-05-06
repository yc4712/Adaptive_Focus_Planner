"""
Replay loop.

For each planner:
  For each simulated user:
    For each day in the simulation:
      For each (task_type, time_of_day) we want to test:
        - generate a plan (via the planner under test)
        - simulate the first block (consume `plan[0]`)
        - log the session and update memory (real memory_updater code path)

Output: a list of SessionOutcome records per planner, ready to be aggregated
into metrics.

The memory and session logs go to per-planner *isolated* files so each
planner gets its own learning history -- otherwise a session logged by
planner A would be visible to planner B's memory query.
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from evaluation.simulator import SessionOutcome, simulate_session
from evaluation.synthetic_users import (
    SimulatedUser,
    TASK_TYPES,
    TIMES_OF_DAY,
)
from memory.memory_updater import append_session_log, update_structured_memory
from utils.io import save_json


PlannerCallable = Callable[..., tuple[list[dict[str, Any]], str]]


@dataclass
class ReplayConfig:
    days: int = 5
    sessions_per_day: int = 3      # one (task, time_of_day) per session
    seed: int = 0
    work_dir: Path = field(default_factory=lambda: Path("data/eval_runs"))


def _isolated_paths(config: ReplayConfig, planner_name: str) -> tuple[Path, Path]:
    """Return (memory_path, session_log_path) for a planner's run."""
    base = config.work_dir / planner_name
    base.mkdir(parents=True, exist_ok=True)
    memory_path = base / "memory.json"
    session_path = base / "sessions.json"
    save_json(memory_path, {})
    save_json(session_path, [])
    return memory_path, session_path


def run_one_planner(
    planner_name: str,
    planner_fn: PlannerCallable,
    users: list[SimulatedUser],
    config: ReplayConfig,
    planner_kwargs_builder: Callable[[SimulatedUser, str, str, int, str, int, Path, Path], dict[str, Any]],
) -> list[SessionOutcome]:
    """
    Run a single planner across all users and all days.

    `planner_kwargs_builder` is a callback that produces the keyword args for
    `planner_fn` -- different planners have different signatures so each one
    needs its own adapter.
    """
    rng = random.Random(config.seed)
    memory_path, session_path = _isolated_paths(config, planner_name)
    outcomes: list[SessionOutcome] = []

    # Schedule of (task, time) tuples per day -- random sampling of the
    # task x time grid.
    schedule_choices = [(t, tod) for t in TASK_TYPES for tod in TIMES_OF_DAY]

    for user in users:
        for day in range(config.days):
            day_rng = random.Random(rng.random())
            day_schedule = day_rng.sample(
                schedule_choices,
                k=min(config.sessions_per_day, len(schedule_choices)),
            )
            for task_type, time_of_day in day_schedule:
                # Pull a plausible energy + last_outcome from the user's
                # history (the last logged outcome, if any).
                energy = day_rng.randint(2, 5)
                last_outcome = (
                    outcomes[-1].outcome if outcomes else "completed"
                )
                difficulty = day_rng.randint(2, 4)
                urgency = day_rng.randint(2, 4)

                kwargs = planner_kwargs_builder(
                    user, task_type, time_of_day, energy, last_outcome,
                    difficulty, urgency,
                    memory_path, session_path,
                )

                try:
                    result = planner_fn(**kwargs)
                except Exception as error:
                    # If the planner crashes, skip this session (and log it
                    # for triage). Don't take down the whole evaluation.
                    print(
                        f"[{planner_name}] {user.user_id} day {day} "
                        f"{task_type}/{time_of_day}: planner error: {error}"
                    )
                    continue

                # Normalize return shape: some planners return plain `plan`,
                # others return `(plan, rationale)`.
                if isinstance(result, tuple) and len(result) == 2:
                    plan, _rationale = result
                else:
                    plan = result

                if not plan:
                    continue

                outcome = simulate_session(
                    user=user,
                    plan_block=plan[0],
                    time_of_day=time_of_day,
                    rng=day_rng,
                )
                outcomes.append(outcome)

                # Real learning loop: log + update memory.
                append_session_log(
                    session_log_path=session_path,
                    user_id=user.user_id,
                    task_type=outcome.task_type,
                    time_of_day=outcome.time_of_day,
                    recommended_focus=outcome.recommended_focus,
                    actual_sustainable_focus=outcome.actual_sustainable_focus,
                    outcome=outcome.outcome,
                    notes="simulated",
                    difficulty=difficulty,
                    urgency=urgency,
                )
                update_structured_memory(memory_path, session_path)

    return outcomes


def cleanup_eval_runs(config: ReplayConfig) -> None:
    """Remove the per-planner isolated directories. Useful between runs."""
    if config.work_dir.exists():
        shutil.rmtree(config.work_dir)
