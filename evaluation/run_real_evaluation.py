"""
Evaluate planners against real user session data.

Two approaches, both per the discussion in the previous round's CHANGES.md:

  A. Chronological prediction error
     For each user, sort sessions by timestamp. For each session N >= 2:
       - feed sessions [0..N-1] into the planner's memory
       - ask the planner what to recommend for session N's context
       - measure |recommended_focus - actual_sustainable_focus|
     Headline metric: mean absolute prediction error (MAE).

  B. Counterfactual completion rate
     For each session N (predicted as in A), apply the synthetic
     simulator's overshoot logic:
       recommended <= actual + 5  -> would have completed
       recommended <= actual + 15 -> would have been interrupted
       recommended >  actual + 15 -> would have been abandoned
     Report counterfactual completion rate per planner.

Approach A measures *prediction accuracy* directly. Approach B is a
counterfactual: it assumes the user would have stopped at the planner's
recommendation, which isn't necessarily true -- frame the result honestly
in the writeup.

Run:

    python -m evaluation.run_real_evaluation                 # default
    python -m evaluation.run_real_evaluation --skip-llm
    python -m evaluation.run_real_evaluation \\
        --sessions data/real_user_sessions.json \\
        --out-dir data/eval_real_runs

Outputs:
    data/eval_real_runs/results.json
    data/eval_real_runs/results.csv
    data/eval_real_runs/per_user_results.csv (for stratified analysis)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from config import HEURISTICS_PATH
from evaluation.run_evaluation import (
    _kwargs_fixed_25,
    _kwargs_fixed_50,
    _kwargs_hardcoded_personalized,
    _kwargs_rule_based,
    _make_llm_kwargs_builder,
    print_summary_table,
)
from memory.memory_updater import append_session_log, update_structured_memory
from planner.adaptive_planner import adaptive_planner
from planner.baseline_planners import (
    fixed_long_focus,
    fixed_pomodoro,
    rule_based_planner,
)
from utils.io import save_json


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = (
    "user_id", "task_type", "time_of_day",
    "actual_sustainable_focus", "outcome",
    "energy", "difficulty", "urgency", "timestamp",
)

# Same task vocabulary the planners speak. Sessions with task_type='other'
# (e.g. gym, grading) are excluded from the eval -- the planner has no
# vocabulary or memory bucket to compare against.
PLANNER_TASK_TYPES = {"coding", "writing", "reading", "admin"}


def load_real_sessions(
    path: Path,
    drop_outliers: bool = True,
    min_user_sessions: int = 2,
) -> list[dict[str, Any]]:
    """Load the real-user session JSON, with sanity filters.

    `min_user_sessions=2` because we need at least 2 sessions per user to
    do any chronological prediction (predict session 2 from session 1).
    """
    with path.open("r", encoding="utf-8") as f:
        sessions = json.load(f)

    cleaned: list[dict[str, Any]] = []
    for s in sessions:
        if drop_outliers and s.get("is_duration_outlier"):
            continue
        if s.get("task_type") not in PLANNER_TASK_TYPES:
            continue
        if any(s.get(f) is None for f in REQUIRED_FIELDS):
            continue
        cleaned.append(s)

    # Drop users with too few sessions to support prediction.
    by_user: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in cleaned:
        by_user[s["user_id"]].append(s)
    return [
        s for s in cleaned
        if len(by_user[s["user_id"]]) >= min_user_sessions
    ]


def group_and_sort(sessions: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group sessions by user_id and sort each group by timestamp."""
    by_user: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sessions:
        by_user[s["user_id"]].append(s)
    for user_id in by_user:
        by_user[user_id].sort(key=lambda s: s["timestamp"])
    return dict(by_user)


# ---------------------------------------------------------------------------
# Per-prediction outcome record
# ---------------------------------------------------------------------------

@dataclass
class PredictionOutcome:
    """The outcome of one planner predicting one held-out real session."""
    user_id: str
    task_type: str
    time_of_day: str
    n_history: int                  # sessions seen by the planner before predicting
    recommended_focus: int          # planner's recommendation
    actual_focus: int               # what the user actually did
    real_outcome: str               # the user's real outcome label
    counterfactual_outcome: str     # what would have happened (Approach B)
    # Break tracking. None when the real session didn't have a valid
    # `break_minutes_before` (e.g. first session of a day, or the value
    # was outside the valid range).
    recommended_break: int | None = None
    actual_break: int | None = None


def absolute_prediction_error(p: PredictionOutcome) -> float:
    return abs(p.recommended_focus - p.actual_focus)


def absolute_break_prediction_error(p: PredictionOutcome) -> float | None:
    if p.recommended_break is None or p.actual_break is None:
        return None
    return abs(p.recommended_break - p.actual_break)


def derive_counterfactual(recommended: int, actual: int) -> str:
    """Mirror the synthetic simulator's overshoot logic so Approach B is
    comparable to the synthetic eval.

    Note: Real users may have chosen a recommendation longer than what the
    planner would output. In that case the planner *under*-recommends; we
    treat under-recommendation as 'completed' (the user could have done
    that much, comfortably).
    """
    overshoot = recommended - actual
    if overshoot <= 5:
        return "completed"
    if overshoot <= 15:
        return "interrupted"
    return "abandoned"


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

@dataclass
class RealReplayConfig:
    sessions_path: Path = Path("data/real_user_sessions.json")
    work_dir: Path = field(default_factory=lambda: Path("data/eval_real_runs"))
    seed: int = 0


def _isolated_paths(work_dir: Path, planner_name: str) -> tuple[Path, Path]:
    base = work_dir / planner_name
    base.mkdir(parents=True, exist_ok=True)
    memory_path = base / "memory.json"
    session_path = base / "sessions.json"
    save_json(memory_path, {})
    save_json(session_path, [])
    return memory_path, session_path


PlannerCallable = Callable[..., Any]


def run_one_planner_real(
    planner_name: str,
    planner_fn: PlannerCallable,
    by_user: dict[str, list[dict[str, Any]]],
    work_dir: Path,
    kwargs_builder: Callable[..., dict[str, Any]],
) -> list[PredictionOutcome]:
    """For each (user, target session N>=2) pair, ask `planner_fn` what
    to recommend, then compare to the real outcome.

    The planner sees sessions [0..N-1] as memory. After prediction, we
    *also* append the real session to the planner's memory so subsequent
    predictions for the same user benefit from accumulating history.
    """
    memory_path, session_path = _isolated_paths(work_dir, planner_name)
    outcomes: list[PredictionOutcome] = []

    for user_id, sessions in by_user.items():
        # Reset this planner's per-user memory at the start of the user.
        # We share one memory file across users (the planners key on
        # user_id) so this is just a clean slate per-user via the keys.
        for n, target in enumerate(sessions):
            if n == 0:
                # No history to predict from -- skip the very first session.
                # (We could try a cold-start prediction, but its error would
                # only reflect the rule-based default; not informative.)
                # We still need to log it so subsequent predictions have it.
                _append_real_session_to_log(session_path, target)
                update_structured_memory(memory_path, session_path)
                continue

            # Build planner kwargs from the target session's context.
            kwargs = kwargs_builder(
                _StubUser(user_id),
                target["task_type"],
                target["time_of_day"],
                target["energy"],
                _previous_outcome(sessions, n),
                target.get("difficulty", 3),
                target.get("urgency", 3),
                memory_path,
                session_path,
            )

            try:
                result = planner_fn(**kwargs)
            except Exception as error:
                print(
                    f"[{planner_name}] {user_id} session {n}: planner error: {error}"
                )
                # Still record the real session in history so the next
                # prediction has it.
                _append_real_session_to_log(session_path, target)
                update_structured_memory(memory_path, session_path)
                continue

            # Normalize plan return shape (some planners return plan only,
            # others return (plan, rationale)).
            if isinstance(result, tuple) and len(result) == 2:
                plan, _rationale = result
            else:
                plan = result

            if not plan:
                _append_real_session_to_log(session_path, target)
                update_structured_memory(memory_path, session_path)
                continue

            recommended = int(plan[0].get("focus", 25))
            recommended_brk = int(plan[0].get("break", 5))
            actual = int(target["actual_sustainable_focus"])

            # Real break: only valid when same_day_as_previous AND the
            # break is in a sensible range (the survey data has -710
            # min and 690 min "breaks" we should ignore).
            from evaluation.break_quality import is_valid_real_break
            if (
                target.get("same_day_as_previous")
                and is_valid_real_break(target.get("break_minutes_before"))
            ):
                actual_brk: int | None = int(target["break_minutes_before"])
            else:
                actual_brk = None

            outcomes.append(PredictionOutcome(
                user_id=user_id,
                task_type=target["task_type"],
                time_of_day=target["time_of_day"],
                n_history=n,
                recommended_focus=recommended,
                actual_focus=actual,
                real_outcome=target["outcome"],
                counterfactual_outcome=derive_counterfactual(recommended, actual),
                recommended_break=recommended_brk,
                actual_break=actual_brk,
            ))

            # After predicting, add the real session to the planner's
            # memory so future predictions for this user benefit.
            _append_real_session_to_log(session_path, target)
            update_structured_memory(memory_path, session_path)

    return outcomes


@dataclass
class _StubUser:
    """Minimal stand-in for SimulatedUser so we can reuse the same
    kwargs builders that the synthetic eval uses."""
    user_id: str


def _previous_outcome(sessions: list[dict[str, Any]], n: int) -> str:
    """Return the outcome of session n-1, or 'completed' as a safe default
    for the first prediction."""
    if n - 1 < 0:
        return "completed"
    return sessions[n - 1].get("outcome", "completed")


def _append_real_session_to_log(session_path: Path, session: dict[str, Any]) -> None:
    """Append a real session record to the planner's session log so it
    accumulates history. We use the real timestamp / actual_sustainable_focus
    so the memory recency-weighting is correct."""
    append_session_log(
        session_log_path=session_path,
        user_id=session["user_id"],
        task_type=session["task_type"],
        time_of_day=session["time_of_day"],
        recommended_focus=session.get("recommended_focus", session["actual_sustainable_focus"]),
        actual_sustainable_focus=session["actual_sustainable_focus"],
        outcome=session["outcome"],
        notes="real_user_session",
        difficulty=session.get("difficulty"),
        urgency=session.get("urgency"),
    )
    # Use the real timestamp instead of "now" -- otherwise recency
    # weighting would treat ancient sessions as "today".
    _patch_last_log_timestamp(session_path, session["timestamp"])


def _patch_last_log_timestamp(session_path: Path, real_ts: str) -> None:
    with session_path.open("r", encoding="utf-8") as f:
        logs = json.load(f)
    if logs:
        logs[-1]["timestamp"] = real_ts
        with session_path.open("w", encoding="utf-8") as f:
            json.dump(logs, f)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def all_real_metrics(outcomes: list[PredictionOutcome]) -> dict[str, Any]:
    """Aggregate per-planner metrics from a list of prediction outcomes."""
    from evaluation.break_quality import (
        aggregate_break_quality,
        score_plan,
    )

    if not outcomes:
        return {
            "n_predictions": 0,
            "mae_focus_minutes": 0.0,
            "counterfactual_completion_rate": 0.0,
            "counterfactual_interruption_rate": 0.0,
            "counterfactual_abandonment_rate": 0.0,
            "mean_recommended_focus": 0.0,
            "mean_actual_focus": 0.0,
            "n_break_predictions": 0,
            "mae_break_minutes": 0.0,
            "break_in_range_rate": 0.0,
        }

    completed = sum(1 for o in outcomes if o.counterfactual_outcome == "completed")
    interrupted = sum(1 for o in outcomes if o.counterfactual_outcome == "interrupted")
    abandoned = sum(1 for o in outcomes if o.counterfactual_outcome == "abandoned")
    n = len(outcomes)

    # Break MAE: only over outcomes where we have a valid actual break.
    break_errors = [
        absolute_break_prediction_error(o)
        for o in outcomes
        if absolute_break_prediction_error(o) is not None
    ]

    # Structural break sanity: score each plan's break vs. its own focus.
    plan_scores = [
        score_plan([{"focus": o.recommended_focus, "break": o.recommended_break or 0}])
        for o in outcomes
        if o.recommended_break is not None
    ]
    break_quality = aggregate_break_quality(plan_scores)

    return {
        "n_predictions": n,
        "mae_focus_minutes": round(mean(absolute_prediction_error(o) for o in outcomes), 2),
        "counterfactual_completion_rate": round(completed / n, 4),
        "counterfactual_interruption_rate": round(interrupted / n, 4),
        "counterfactual_abandonment_rate": round(abandoned / n, 4),
        "mean_recommended_focus": round(mean(o.recommended_focus for o in outcomes), 2),
        "mean_actual_focus": round(mean(o.actual_focus for o in outcomes), 2),
        "n_break_predictions": len(break_errors),
        "mae_break_minutes": round(mean(break_errors), 2) if break_errors else 0.0,
        "break_in_range_rate": break_quality["break_in_range_rate"],
    }


def per_user_breakdown(
    outcomes_by_planner: dict[str, list[PredictionOutcome]],
) -> list[dict[str, Any]]:
    """Per-(planner, user) MAE for stratified analysis."""
    rows: list[dict[str, Any]] = []
    for planner, outcomes in outcomes_by_planner.items():
        per_user: defaultdict[str, list[PredictionOutcome]] = defaultdict(list)
        for o in outcomes:
            per_user[o.user_id].append(o)
        for user_id, user_outcomes in per_user.items():
            rows.append({
                "planner": planner,
                "user_id": user_id,
                "n_predictions": len(user_outcomes),
                "mae_focus_minutes": round(
                    mean(absolute_prediction_error(o) for o in user_outcomes), 2
                ),
                "counterfactual_completion_rate": round(
                    sum(1 for o in user_outcomes if o.counterfactual_outcome == "completed")
                    / len(user_outcomes), 4
                ),
            })
    return rows


def write_outcomes_table(
    outcomes_by_planner: dict[str, list[PredictionOutcome]],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {
        name: all_real_metrics(outcomes)
        for name, outcomes in outcomes_by_planner.items()
    }
    out_dir.mkdir(parents=True, exist_ok=True)

    # Aggregate JSON + CSV
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))

    if summary:
        any_row = next(iter(summary.values()))
        fieldnames = ["planner"] + list(any_row.keys())
        with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for name, metrics in summary.items():
                writer.writerow({"planner": name, **metrics})

    # Per-user CSV for stratified analysis.
    per_user_rows = per_user_breakdown(outcomes_by_planner)
    if per_user_rows:
        with (out_dir / "per_user_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_user_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_user_rows)

    print(f"Saved {out_dir/'results.json'}")
    print(f"Saved {out_dir/'results.csv'}")
    print(f"Saved {out_dir/'per_user_results.csv'}")
    return summary


# ---------------------------------------------------------------------------
# Planner specs
# ---------------------------------------------------------------------------

def all_planner_specs(skip_llm: bool) -> list[tuple[str, PlannerCallable, Callable]]:
    base: list[tuple[str, PlannerCallable, Callable]] = [
        ("fixed_25",               fixed_pomodoro,        _kwargs_fixed_25),
        ("fixed_50",               fixed_long_focus,      _kwargs_fixed_50),
        ("rule_based",             rule_based_planner,    _kwargs_rule_based),
        ("hardcoded_personalized", adaptive_planner,      _kwargs_hardcoded_personalized),
    ]
    if skip_llm:
        return base

    from llm.personalized_llm_planner import generate_personalized_llm_plan
    return base + [
        ("llm_only",      generate_personalized_llm_plan, _make_llm_kwargs_builder(False, False)),
        ("llm_memory",    generate_personalized_llm_plan, _make_llm_kwargs_builder(True,  False)),
        ("llm_retrieval", generate_personalized_llm_plan, _make_llm_kwargs_builder(False, True)),
        ("llm_full",      generate_personalized_llm_plan, _make_llm_kwargs_builder(True,  True)),
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path,
                        default=Path("data/real_user_sessions.json"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/eval_real_runs"))
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip LLM ablation variants. Useful in CI / no API key.")
    parser.add_argument("--keep-outliers", action="store_true",
                        help="Don't filter sessions flagged as duration outliers.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.skip_llm and not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set; falling back to --skip-llm.")
        args.skip_llm = True

    sessions = load_real_sessions(
        args.sessions,
        drop_outliers=not args.keep_outliers,
    )
    by_user = group_and_sort(sessions)

    print(f"Loaded {len(sessions)} sessions across {len(by_user)} users.")
    for user_id, user_sessions in sorted(by_user.items()):
        print(f"  {user_id}: {len(user_sessions)} sessions")
    print()

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outcomes_by_planner: dict[str, list[PredictionOutcome]] = {}
    for name, planner_fn, kwargs_builder in all_planner_specs(args.skip_llm):
        print(f"Running planner: {name}")
        outcomes = run_one_planner_real(
            planner_name=name,
            planner_fn=planner_fn,
            by_user=by_user,
            work_dir=args.out_dir,
            kwargs_builder=kwargs_builder,
        )
        outcomes_by_planner[name] = outcomes
        print(f"  -> {len(outcomes)} predictions")

    summary = write_outcomes_table(outcomes_by_planner, args.out_dir)
    print_summary_table(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
