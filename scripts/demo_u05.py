"""
Live demo script for the presentation.

Walks through the agentic workflow on user u05's real session history:
  1. Load u05's history into structured memory.
  2. Show the memory state (mean / std / n_eff per cell).
  3. Generate plans from every planner variant for a fixed context.
  4. Highlight the rationale + cited evidence for the LLM variant.
  5. Show what happens after a session: log feedback, update memory,
     replan -- including the agentic self-check on the LLM output.

Usage:
  python -m scripts.demo_u05 --skip-llm        # offline, fast
  python -m scripts.demo_u05                   # with LLM (needs API key)

The script prints each step with section headers so it's easy to
follow on screen during a presentation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from memory.memory_store import (
    get_memory_break,
    get_memory_focus,
    get_memory_stats,
)
from memory.memory_updater import append_session_log, update_structured_memory
from utils.io import save_json


DEMO_USER = "u05"
DEMO_TASK = "reading"
DEMO_TIME = "first"
DEMO_ENERGY = 3
DEMO_DIFFICULTY = 4
DEMO_URGENCY = 3
DEMO_LAST_OUTCOME = "completed"
DEMO_DIR = Path("data/demo_u05")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def subbanner(title: str) -> None:
    print()
    print("-" * 72)
    print(f"  {title}")
    print("-" * 72)


def print_plan(plan: list[dict], rationale: str = "") -> None:
    for i, block in enumerate(plan, 1):
        print(
            f"  block {i}: {block['focus']:>2d} min focus, "
            f"{block['break']:>2d} min break  ({block['task']})"
        )
    if rationale:
        print()
        print("  rationale:")
        for line in rationale.split("\n"):
            print(f"    {line}")


# ---------------------------------------------------------------------------
# Step 1: load u05's real history into structured memory
# ---------------------------------------------------------------------------

def step1_seed_memory() -> tuple[Path, Path]:
    banner("Step 1 -- seed memory from u05's real session history")
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    memory_path = DEMO_DIR / "memory.json"
    session_path = DEMO_DIR / "sessions.json"
    save_json(memory_path, {})
    save_json(session_path, [])

    with open("data/real_user_sessions.json", "r", encoding="utf-8") as f:
        all_sessions = json.load(f)
    u05_sessions = [
        s for s in all_sessions
        if s["user_id"] == DEMO_USER
        and not s.get("is_duration_outlier")
        and s["task_type"] in {"coding", "writing", "reading", "admin"}
    ]
    u05_sessions.sort(key=lambda s: s["timestamp"])

    print(f"  Loading {len(u05_sessions)} sessions for {DEMO_USER} into the planner's memory.")
    print(f"  Each session updates the {DEMO_USER}-specific structured memory.")
    print()

    # Append each in chronological order, replicating real history.
    for s in u05_sessions:
        append_session_log(
            session_log_path=session_path,
            user_id=s["user_id"],
            task_type=s["task_type"],
            time_of_day=s["time_of_day"],
            recommended_focus=s.get("recommended_focus", s["actual_sustainable_focus"]),
            actual_sustainable_focus=s["actual_sustainable_focus"],
            outcome=s["outcome"],
            notes=s.get("notes", ""),
            difficulty=s.get("difficulty"),
            urgency=s.get("urgency"),
        )
        # Use the real timestamp so recency weighting is correct.
        with open(session_path, "r", encoding="utf-8") as f:
            logs = json.load(f)
        logs[-1]["timestamp"] = s["timestamp"]
        with open(session_path, "w", encoding="utf-8") as f:
            json.dump(logs, f)
    update_structured_memory(memory_path, session_path)

    return memory_path, session_path


# ---------------------------------------------------------------------------
# Step 2: show what memory looks like after seeding
# ---------------------------------------------------------------------------

def step2_show_memory(memory_path: Path) -> None:
    banner("Step 2 -- inspect u05's structured memory")
    with open(memory_path, "r", encoding="utf-8") as f:
        memory = json.load(f)

    user_mem = memory.get(DEMO_USER, {})
    cell_keys = sorted(
        k for k in user_mem.keys()
        if not k.endswith("_stats") and not k.endswith("_break")
    )
    if not cell_keys:
        print("  (memory is empty)")
        return

    print(f"  cell                  | recommended | mean   std   n_eff")
    print(f"  ----------------------+-------------+----------------------")
    for k in cell_keys:
        rec = user_mem[k]
        stats = user_mem.get(k + "_stats", {})
        mean = stats.get("mean", "?")
        std = stats.get("std", "?")
        n_eff = stats.get("n_eff", "?")
        print(f"  {k:<22s}|     {rec:>3d}     | {mean!s:>5s}  {std!s:>5s}   {n_eff!s}")

    print()
    print(f"  The cell we'll plan against today is `{DEMO_TASK}_{DEMO_TIME}`.")
    print(f"  This is the cell with the most sessions for u05.")


# ---------------------------------------------------------------------------
# Step 3: generate plans from every variant
# ---------------------------------------------------------------------------

def step3_generate_plans(memory_path: Path, session_path: Path, skip_llm: bool) -> dict:
    banner("Step 3 -- generate plans from every planner variant")
    from planner.adaptive_planner import adaptive_planner
    from planner.baseline_planners import (
        fixed_long_focus,
        fixed_pomodoro,
        rule_based_planner,
    )

    print(f"  Context for all planners:")
    print(f"    user={DEMO_USER}, task={DEMO_TASK}, time={DEMO_TIME}")
    print(f"    energy={DEMO_ENERGY}, difficulty={DEMO_DIFFICULTY}, "
          f"urgency={DEMO_URGENCY}, last_outcome={DEMO_LAST_OUTCOME}")

    plans: dict = {}

    subbanner("fixed_25 (Pomodoro 25/5 -- no personalization)")
    plans["fixed_25"] = fixed_pomodoro(DEMO_TASK)
    print_plan(plans["fixed_25"])

    subbanner("fixed_50 (long blocks 50/10 -- no personalization)")
    plans["fixed_50"] = fixed_long_focus(DEMO_TASK)
    print_plan(plans["fixed_50"])

    subbanner("rule_based (heuristic-based, no personal memory)")
    plans["rule_based"] = rule_based_planner(
        DEMO_TASK, DEMO_TIME, DEMO_ENERGY, DEMO_LAST_OUTCOME,
        difficulty=DEMO_DIFFICULTY, urgency=DEMO_URGENCY,
    )
    print_plan(plans["rule_based"])

    subbanner("hardcoded_personalized (rule_based + memory blending)")
    plan, rationale = adaptive_planner(
        user_id=DEMO_USER,
        task_type=DEMO_TASK,
        time_of_day=DEMO_TIME,
        energy=DEMO_ENERGY,
        last_outcome=DEMO_LAST_OUTCOME,
        memory_path=memory_path,
        heuristics_path=Path("data/heuristics.json"),
        session_log_path=session_path,
    )
    plans["hardcoded_personalized"] = plan
    print_plan(plan, rationale)

    if not skip_llm:
        subbanner("llm_full (LLM + memory + retrieval -- the agentic variant)")
        from llm.personalized_llm_planner import generate_personalized_llm_plan
        from retrieval.retriever import RAGRetriever
        retriever = RAGRetriever()
        rag_evidence = retriever.retrieve({
            "task_type": DEMO_TASK, "time_of_day": DEMO_TIME,
            "energy_level": DEMO_ENERGY, "last_outcome": DEMO_LAST_OUTCOME,
            "difficulty": DEMO_DIFFICULTY, "urgency": DEMO_URGENCY,
        }, top_k=5)
        with open(memory_path, "r", encoding="utf-8") as f:
            mem = json.load(f)
        memory_focus = get_memory_focus(mem, DEMO_USER, DEMO_TASK, DEMO_TIME)
        memory_stats = get_memory_stats(mem, DEMO_USER, DEMO_TASK, DEMO_TIME)
        memory_break, memory_break_stats = get_memory_break(
            mem, DEMO_USER, DEMO_TASK, DEMO_TIME,
        )

        plan, rationale = generate_personalized_llm_plan(
            user_id=DEMO_USER,
            task_type=DEMO_TASK,
            time_of_day=DEMO_TIME,
            energy=DEMO_ENERGY,
            last_outcome=DEMO_LAST_OUTCOME,
            memory_focus=memory_focus,
            retrieved_evidence=rag_evidence,
            difficulty=DEMO_DIFFICULTY,
            urgency=DEMO_URGENCY,
            memory_stats=memory_stats,
            memory_break=memory_break,
            memory_break_stats=memory_break_stats,
            enable_self_check=True,
        )
        plans["llm_full"] = plan
        print_plan(plan, rationale)

    return plans


# ---------------------------------------------------------------------------
# Step 4: simulate session feedback + replanning agent
# ---------------------------------------------------------------------------

def step4_replan_after_feedback(
    plans: dict,
    memory_path: Path,
    session_path: Path,
    skip_llm: bool,
) -> None:
    banner("Step 4 -- the replanning agent reacts to user feedback")

    chosen_planner = "hardcoded_personalized" if skip_llm else "llm_full"
    chosen_plan = plans[chosen_planner]
    print(f"  User went with the {chosen_planner} plan.")
    print(f"  Block 1 was {chosen_plan[0]['focus']} min recommended.")
    print(f"  Simulated feedback: user got interrupted at minute 22, "
          f"interruption lasted 12 min.")
    print()

    from config import HEURISTICS_PATH, MEMORY_PATH as ORIG_MEM, SESSION_LOG_PATH as ORIG_SESS
    import config as _config

    # Point the replanner at our isolated demo paths so we don't mutate
    # the project's real memory file mid-demo.
    _config.MEMORY_PATH = memory_path
    _config.SESSION_LOG_PATH = session_path

    try:
        from planner.replanning_agent import replan_after_feedback
        new_plan, rationale = replan_after_feedback(
            planner_type=chosen_planner if not skip_llm else "rule_based",
            current_plan=chosen_plan,
            user_id=DEMO_USER,
            task_type=DEMO_TASK,
            time_of_day=DEMO_TIME,
            energy=DEMO_ENERGY,
            feedback_outcome="interrupted",
            actual_sustainable_focus=22,
            interruption_minutes=12,
            difficulty=DEMO_DIFFICULTY,
            urgency=DEMO_URGENCY,
        )
    finally:
        _config.MEMORY_PATH = ORIG_MEM
        _config.SESSION_LOG_PATH = ORIG_SESS

    print("  Revised plan for the remaining blocks (was blocks 2 and 3):")
    for i, block in enumerate(new_plan, start=2):
        print(
            f"  block {i}: {block['focus']:>2d} min focus, "
            f"{block['break']:>2d} min break  ({block['task']})"
        )
    if rationale:
        print()
        print("  rationale:")
        for line in rationale.split("\n"):
            print(f"    {line}")
    print()
    print("  Notice:")
    print("    - Focus was capped to ~22 min to match what u05 just sustained.")
    print("    - The next break was trimmed because the 12-min interruption")
    print("      already provided break recovery (interruption-as-break).")


# ---------------------------------------------------------------------------
# Step 5: closing summary
# ---------------------------------------------------------------------------

def step5_closing() -> None:
    banner("Demo summary -- the agentic loop")
    print(
        """
  Sense    -- read user context (task, time, energy, difficulty, urgency)
  Recall   -- structured memory: per-cell mean/std/n_eff, with confidence
  Retrieve -- RAG over 670+ academic chunks, query mixes domain vocab
  Plan     -- LLM produces a 3-block plan with structured output
  Self-check -- validator runs on the plan; regenerates if it's malformed
  Act      -- return the plan to the user
  Observe  -- user reports outcome (completed / interrupted / etc.)
  Reflect  -- session log + memory update + replanning agent revises
              the remaining plan, with energy decay and time drift
"""
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip the LLM step. Useful when no API key.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.skip_llm and not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set; falling back to --skip-llm.")
        args.skip_llm = True

    memory_path, session_path = step1_seed_memory()
    step2_show_memory(memory_path)
    plans = step3_generate_plans(memory_path, session_path, args.skip_llm)
    step4_replan_after_feedback(plans, memory_path, session_path, args.skip_llm)
    step5_closing()
    return 0


if __name__ == "__main__":
    sys.exit(main())
