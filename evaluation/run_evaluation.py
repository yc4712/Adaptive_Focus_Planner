"""
Main evaluation runner.

Run from the project root:

    python -m evaluation.run_evaluation                  # default config
    python -m evaluation.run_evaluation --users 10 --days 5
    python -m evaluation.run_evaluation --skip-llm       # skip OpenAI calls

This produces a comparison table across all planners, written to:
    data/eval_runs/results.json
    data/eval_runs/results.csv

The default config (5 users, 3 days, 3 sessions/day) is fast enough to run
end-to-end without an API key if --skip-llm is set: 5 * 3 * 3 = 45 sessions
per planner * 4 non-LLM planners = 180 sessions in a few seconds.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Callable

from config import HEURISTICS_PATH
from evaluation.metrics import all_metrics
from evaluation.replay import ReplayConfig, cleanup_eval_runs, run_one_planner
from evaluation.simulator import SessionOutcome
from evaluation.synthetic_users import generate_users
from planner.adaptive_planner import adaptive_planner
from planner.baseline_planners import (
    fixed_long_focus,
    fixed_pomodoro,
    rule_based_planner,
)


# --- Per-planner kwargs adapters --------------------------------------------
#
# Each planner has a different call signature. These builders take the
# common simulator inputs (user, task, tod, energy, last_outcome, difficulty,
# urgency) and produce the right kwargs dict for `planner_fn`.

def _kwargs_fixed_25(user, task, tod, energy, last, difficulty, urgency, mem_path, sess_path):
    return {"task_type": task}


def _kwargs_fixed_50(user, task, tod, energy, last, difficulty, urgency, mem_path, sess_path):
    return {"task_type": task}


def _kwargs_rule_based(user, task, tod, energy, last, difficulty, urgency, mem_path, sess_path):
    return {
        "task_type": task,
        "time_of_day": tod,
        "energy": energy,
        "last_outcome": last,
        "difficulty": difficulty,
        "urgency": urgency,
    }


def _kwargs_hardcoded_personalized(
    user, task, tod, energy, last, difficulty, urgency, mem_path, sess_path,
):
    return {
        "user_id": user.user_id,
        "task_type": task,
        "time_of_day": tod,
        "energy": energy,
        "last_outcome": last,
        "memory_path": mem_path,
        "heuristics_path": HEURISTICS_PATH,
        # Passing session_log_path enables the confidence-aware blending in
        # adaptive_planner (the _memory_blend_weight ramp). Without it, the
        # planner runs in backwards-compat mode (alpha=1.0) and fully trusts
        # the memory value even when there's only 1 session of evidence.
        "session_log_path": sess_path,
    }


def _make_llm_kwargs_builder(use_memory: bool, use_retrieval: bool):
    """Returns a kwargs-builder for one of the four LLM ablation variants."""
    def builder(user, task, tod, energy, last, difficulty, urgency, mem_path, sess_path):
        # Lazy import: only needed when --skip-llm is False.
        from memory.memory_store import get_memory_break, get_memory_focus, get_memory_stats
        from retrieval.retriever import RAGRetriever
        from utils import load_json

        memory_focus = None
        memory_stats = None
        memory_break = None
        memory_break_stats = None
        if use_memory:
            mem = load_json(mem_path, {})
            memory_focus = get_memory_focus(mem, user.user_id, task, tod)
            memory_stats = get_memory_stats(mem, user.user_id, task, tod)
            memory_break, memory_break_stats = get_memory_break(
                mem, user.user_id, task, tod,
            )

        rag_evidence: list[dict[str, Any]] = []
        if use_retrieval:
            retriever = RAGRetriever()
            rag_evidence = retriever.retrieve(
                {
                    "task_type": task,
                    "time_of_day": tod,
                    "energy_level": energy,
                    "last_outcome": last,
                    "difficulty": difficulty,
                    "urgency": urgency,
                },
                top_k=5,
            )

        return {
            "user_id": user.user_id,
            "task_type": task,
            "time_of_day": tod,
            "energy": energy,
            "last_outcome": last,
            "memory_focus": memory_focus,
            "memory_stats": memory_stats,
            "memory_break": memory_break,
            "memory_break_stats": memory_break_stats,
            "retrieved_evidence": rag_evidence,
            "difficulty": difficulty,
            "urgency": urgency,
        }
    return builder


def all_planner_specs(skip_llm: bool) -> list[tuple[str, Callable, Callable]]:
    """
    Returns [(name, planner_fn, kwargs_builder)] for every planner under test.
    """
    base: list[tuple[str, Callable, Callable]] = [
        ("fixed_25",               fixed_pomodoro,        _kwargs_fixed_25),
        ("fixed_50",               fixed_long_focus,      _kwargs_fixed_50),
        ("rule_based",             rule_based_planner,    _kwargs_rule_based),
        ("hardcoded_personalized", adaptive_planner,      _kwargs_hardcoded_personalized),
    ]
    if skip_llm:
        return base

    # Lazy import so envs without openai can still run the non-LLM eval.
    from llm.personalized_llm_planner import generate_personalized_llm_plan
    return base + [
        ("llm_only",      generate_personalized_llm_plan, _make_llm_kwargs_builder(False, False)),
        ("llm_memory",    generate_personalized_llm_plan, _make_llm_kwargs_builder(True,  False)),
        ("llm_retrieval", generate_personalized_llm_plan, _make_llm_kwargs_builder(False, True)),
        ("llm_full",      generate_personalized_llm_plan, _make_llm_kwargs_builder(True,  True)),
    ]


# --- Reporting --------------------------------------------------------------

def write_outcomes_table(
    outcomes_by_planner: dict[str, list[SessionOutcome]],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Aggregate metrics + write JSON and CSV reports."""
    summary: dict[str, dict[str, Any]] = {}
    for name, outcomes in outcomes_by_planner.items():
        summary[name] = all_metrics(outcomes)

    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = out_dir / "results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # CSV
    csv_path = out_dir / "results.csv"
    if summary:
        any_row = next(iter(summary.values()))
        fieldnames = ["planner"] + list(any_row.keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for name, metrics in summary.items():
                writer.writerow({"planner": name, **metrics})

    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")
    return summary


def print_summary_table(summary: dict[str, dict[str, Any]]) -> None:
    if not summary:
        print("No results.")
        return

    headers = ["planner"] + list(next(iter(summary.values())).keys())
    col_widths = [max(len(h), 22) for h in headers]
    sep = " | "

    print()
    print(sep.join(h.ljust(w) for h, w in zip(headers, col_widths)))
    print(sep.join("-" * w for w in col_widths))
    for name, metrics in summary.items():
        row = [name] + [str(metrics[k]) for k in headers[1:]]
        print(sep.join(v.ljust(w) for v, w in zip(row, col_widths)))


# --- Main -------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=5)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--sessions-per-day", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip the four LLM ablation variants. Useful in CI "
                             "and when running without OPENAI_API_KEY.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/eval_runs"))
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

    users = generate_users(args.users, seed=args.seed)
    print(f"Generated {len(users)} synthetic users:")
    for u in users:
        print(f"  {u.user_id} ({u.archetype})")
    print()

    outcomes_by_planner: dict[str, list[SessionOutcome]] = {}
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
