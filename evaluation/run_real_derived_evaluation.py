"""
Run the planner ablation against synthetic users *derived from real user data*.

Same structure as ``run_evaluation.py`` -- runs every planner across
the population for M days with N sessions/day and reports the MAE +
counterfactual outcome metrics. The key difference is the user
population: instead of five hand-tuned archetypes
(early_deep_worker, midday_steady, etc.), we build one SimulatedUser
per real respondent, with their hidden focus profile shaped by their
actual sessions.

This sits between the two existing evals:
  - run_evaluation.py:       synthetic users, synthetic patterns
  - run_real_evaluation.py:  real users, real history (no simulation)
  - run_real_derived_evaluation.py (this file):
                             synthetic users SHAPED LIKE real ones,
                             so we can run as many sessions as we want
                             without burning through a fixed history

Useful for: stress-testing what would happen if our actual
respondents kept using the planner for longer, where the real-data
eval can only score 19 predictions because that's all we collected.

Run from the repo root:
    python -m evaluation.run_real_derived_evaluation --skip-llm
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from evaluation.real_derived_users import build_users_from_real_data
from evaluation.replay import ReplayConfig, cleanup_eval_runs, run_one_planner
from evaluation.run_evaluation import (
    all_planner_specs,
    print_summary_table,
    write_outcomes_table,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path,
                        default=Path("data/real_user_sessions.json"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--sessions-per-day", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/eval_real_derived_runs"))
    parser.add_argument("--keep-outliers", action="store_true",
                        help="Don't filter sessions flagged as duration outliers "
                             "before building user profiles.")
    parser.add_argument("--min-sessions-per-user", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.skip_llm and not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set; falling back to --skip-llm.")
        args.skip_llm = True

    config = ReplayConfig(
        days=args.days,
        sessions_per_day=args.sessions_per_day,
        seed=args.seed,
        work_dir=args.out_dir,
    )
    cleanup_eval_runs(config)

    users = build_users_from_real_data(
        args.sessions,
        drop_outliers=not args.keep_outliers,
        min_sessions_per_user=args.min_sessions_per_user,
    )
    if not users:
        print(
            "No users could be built from the real session data. Either the "
            "file is empty, all sessions are outliers, or every user had "
            f"fewer than {args.min_sessions_per_user} sessions."
        )
        return 1

    print(f"Built {len(users)} synthetic users from {args.sessions}:")
    for u in users:
        # Show the user's mean focus across all cells -- a quick sanity
        # check that the profile matches their real-data behavior.
        all_focuses = [
            v for cells in u.focus_minutes.values() for v in cells.values()
        ]
        avg = sum(all_focuses) / len(all_focuses) if all_focuses else 0
        print(
            f"  {u.user_id} (avg focus {avg:.0f} min, "
            f"noise_sd {u.noise_sd:.1f}, interruption_prob {u.interruption_prob:.2f})"
        )
    print()

    outcomes_by_planner = {}
    for name, planner_fn, kwargs_builder in all_planner_specs(args.skip_llm):
        print(f"Running planner: {name}")
        outcomes = run_one_planner(
            planner_name=name,
            planner_fn=planner_fn,
            users=users,
            config=config,
            planner_kwargs_builder=kwargs_builder,
        )
        outcomes_by_planner[name] = outcomes
        print(f"  -> {len(outcomes)} sessions")

    summary = write_outcomes_table(outcomes_by_planner, args.out_dir)
    print_summary_table(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
