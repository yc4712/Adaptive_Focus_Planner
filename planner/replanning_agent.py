from __future__ import annotations

from typing import Any

from config import KNOWLEDGE_CORPUS_PATH, MEMORY_PATH, SESSION_LOG_PATH
from llm.personalized_llm_planner import generate_personalized_llm_plan
from memory.memory_store import get_memory_focus, retrieve_memory
from memory.memory_updater import append_session_log, update_structured_memory
from planner.adaptive_planner import apply_memory_to_plan
from retrieval.heuristic_retriever import retrieve_knowledge

PlanBlock = dict[str, Any]


def revise_plan_hardcoded(
    current_plan: list[PlanBlock],
    actual_sustainable_focus: int,
    feedback_outcome: str,
) -> list[PlanBlock]:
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

    if planner_type == "personalized_llm":
        memory_items = retrieve_memory(
            memory_path=MEMORY_PATH,
            session_log_path=SESSION_LOG_PATH,
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
        )
        knowledge_items = retrieve_knowledge(
            knowledge_path=KNOWLEDGE_CORPUS_PATH,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            last_outcome=feedback_outcome,
        )
        plan, rationale = generate_personalized_llm_plan(
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            last_outcome=feedback_outcome,
            memory_focus=memory_focus,
            retrieved_heuristics=[item["text"] for item in knowledge_items]
            + [item["text"] for item in memory_items],
        )
        return plan, rationale

    remaining = revise_plan_hardcoded(
        current_plan=current_plan,
        actual_sustainable_focus=actual_sustainable_focus,
        feedback_outcome=feedback_outcome,
    )
    if memory_focus is not None:
        remaining = apply_memory_to_plan(remaining, memory_focus)

    rationale = (
        f"Logged the first block outcome, updated structured memory, then revised the remaining "
        f"blocks after feedback='{feedback_outcome}' "
        f"and actual_sustainable_focus={actual_sustainable_focus}."
    )
    return remaining, rationale
