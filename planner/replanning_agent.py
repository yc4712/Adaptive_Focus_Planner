"""
Replanning agent.

After the first block executes, the user reports an outcome and an
actually-sustainable focus length. We:

1. log the session
2. update structured memory (running average of sustainable focus by
   user / task / time of day)
3. revise the remaining blocks, either with the LLM (personalized path)
   or with a small hard-coded rule (other planners)
"""

from __future__ import annotations

from typing import Any

from config import MEMORY_PATH, SESSION_LOG_PATH
from llm.personalized_llm_planner import generate_personalized_llm_plan
from memory.memory_store import get_memory_focus, get_memory_stats
from memory.memory_updater import append_session_log, update_structured_memory
from planner.adaptive_planner import apply_memory_to_plan
from retrieval.retriever import RAGRetriever

PlanBlock = dict[str, Any]


def revise_plan_hardcoded(
    current_plan: list[PlanBlock],
    actual_sustainable_focus: int,
    feedback_outcome: str,
) -> list[PlanBlock]:
    """Hard-coded revision used by the non-LLM planners."""
    if not current_plan:
        return []

    remaining = [dict(block) for block in current_plan[1:]]
    for block in remaining:
        if feedback_outcome in {"interrupted", "abandoned"}:
            block["focus"] = max(15, min(int(block["focus"]), actual_sustainable_focus))
            block["break"] = max(int(block["break"]), 10)
        elif feedback_outcome == "extended":
            block["focus"] = min(60, max(int(block["focus"]), actual_sustainable_focus))
            block["break"] = max(int(block["break"]), 5)
    return remaining


def replan_after_feedback(
    planner_type: str,
    current_plan: list[PlanBlock],
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    feedback_outcome: str,
    actual_sustainable_focus: int,
    notes: str = "",
) -> tuple[list[PlanBlock], str]:
    if not current_plan:
        raise ValueError("No current plan available for replanning.")

    # 1. log + update memory
    append_session_log(
        session_log_path=SESSION_LOG_PATH,
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        recommended_focus=int(current_plan[0]["focus"]),
        actual_sustainable_focus=actual_sustainable_focus,
        outcome=feedback_outcome,
        notes=notes,
    )
    updated_memory = update_structured_memory(MEMORY_PATH, SESSION_LOG_PATH)
    memory_focus = get_memory_focus(updated_memory, user_id, task_type, time_of_day)
    memory_stats = get_memory_stats(updated_memory, user_id, task_type, time_of_day)

    # 2. LLM-based replan
    if planner_type in {"personalized_llm", "llm_full", "llm_memory", "llm_retrieval", "llm_only"}:
        # use_memory and use_retrieval mirror the orchestrator's ablation flags
        use_memory = planner_type in {"personalized_llm", "llm_full", "llm_memory"}
        use_retrieval = planner_type in {"personalized_llm", "llm_full", "llm_retrieval"}

        memory_focus_for_llm = memory_focus if use_memory else None
        memory_stats_for_llm = memory_stats if use_memory else None

        rag_evidence: list[dict[str, Any]] = []
        if use_retrieval:
            retriever = RAGRetriever()
            rag_evidence = retriever.retrieve(
                {
                    "task_type": task_type,
                    "time_of_day": time_of_day,
                    "energy_level": energy,
                    "last_outcome": feedback_outcome,
                    "notes": (
                        f"user {user_id} replanning after {feedback_outcome} outcome"
                    ),
                },
                top_k=5,
                fetch_k=15,
            )

        return generate_personalized_llm_plan(
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            last_outcome=feedback_outcome,
            memory_focus=memory_focus_for_llm,
            memory_stats=memory_stats_for_llm,
            retrieved_evidence=rag_evidence,
        )

    # 3. hard-coded replan for non-LLM planners
    remaining = revise_plan_hardcoded(
        current_plan=current_plan,
        actual_sustainable_focus=actual_sustainable_focus,
        feedback_outcome=feedback_outcome,
    )
    if memory_focus is not None:
        remaining = apply_memory_to_plan(remaining, memory_focus)

    rationale = (
        f"Logged the first block outcome, updated structured memory, then "
        f"revised the remaining blocks after feedback='{feedback_outcome}' "
        f"and actual_sustainable_focus={actual_sustainable_focus}."
    )
    return remaining, rationale
