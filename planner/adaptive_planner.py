from __future__ import annotations

from pathlib import Path
from typing import Any

from utils import load_json

from .baseline_planners import rule_based_planner
from .rationale import build_adaptive_rationale

LOW_ENERGY_HINTS = ("low energy", "lighter", "easier", "shallow")
HIGH_ENERGY_HINTS = ("deep work", "high energy", "longer", "sustained")
BREAK_HINTS = ("break", "recovery", "rest")
CONTEXT_SWITCH_HINTS = ("context-switch", "switching", "same task")

def get_memory_focus(
    memory: dict[str, dict[str, int]],
    user_id: str,
    task_type: str,
    time_of_day: str,
) -> int | None:
    user_memory = memory.get(user_id, {})
    key = f"{task_type}_{time_of_day}"
    return user_memory.get(key)


def retrieve_heuristics(
    heuristics: list[dict[str, Any]],
    task_type: str,
    energy: int,
    time_of_day: str,
) -> list[str]:
    matched = []

    for item in heuristics:
        tags = item.get("tags", [])

        if task_type in tags or time_of_day in tags:
            matched.append(item["text"])
        elif energy <= 2 and "low_energy" in tags:
            matched.append(item["text"])
        elif energy >= 4 and "high_energy" in tags:
            matched.append(item["text"])

    return matched[:3]


def apply_memory_to_plan(
    plan: list[dict[str, Any]],
    memory_focus: int | None,
) -> list[dict[str, Any]]:
    if memory_focus is None:
        return plan

    updated = [dict(block) for block in plan]

    if len(updated) >= 1:
        updated[0]["focus"] = memory_focus
        if memory_focus >= 40:
            updated[0]["break"] = 10

    if len(updated) >= 3:
        updated[2]["focus"] = memory_focus
        if memory_focus >= 40:
            updated[2]["break"] = 10

    return updated

def apply_retrieved_guidance_to_plan(plan: list[dict[str, Any]], 
                                     guidance: list[str], 
                                     task_type: str, 
                                     energy: int) -> list[dict[str, Any]]:
    updated = [dict(block) for block in plan]
    if not updated or not guidance:
        return updated
    joined = ' '.join(guidance).lower()
    if any(h in joined for h in LOW_ENERGY_HINTS) and energy <= 2:
        for idx in (0, 2):
            if idx < len(updated):
                updated[idx]['focus'] = max(15, min(updated[idx]['focus'], 25))
                updated[idx]['break'] = max(updated[idx]['break'], 5)
    if any(h in joined for h in HIGH_ENERGY_HINTS) and energy >= 4:
        for idx in (0, 2):
            if idx < len(updated):
                updated[idx]['focus'] = min(60, max(updated[idx]['focus'], 40))
                updated[idx]['break'] = max(updated[idx]['break'], 10)
    if any(h in joined for h in BREAK_HINTS):
        for block in updated:
            block['break'] = max(block['break'], 5)
    if any(h in joined for h in CONTEXT_SWITCH_HINTS) and len(updated) >= 2 and energy >= 4:
        updated[1]['task'] = task_type
    return updated

def adaptive_planner(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_path: Path,
    heuristics_path: Path,
) -> tuple[list[dict[str, Any]], str]:
    memory = load_json(memory_path, {})
    heuristics = load_json(heuristics_path, [])
    base_plan = rule_based_planner(task_type, time_of_day, energy, last_outcome)
    memory_focus = get_memory_focus(memory, user_id, task_type, time_of_day)
    guidance = retrieve_heuristics(heuristics, task_type, energy, time_of_day)
    final_plan = apply_memory_to_plan(base_plan, memory_focus)
    final_plan = apply_retrieved_guidance_to_plan(final_plan, guidance, task_type, energy)
    rationale = build_adaptive_rationale(task_type=task_type, 
                                         time_of_day=time_of_day, 
                                         energy=energy, 
                                         last_outcome=last_outcome, 
                                         memory_focus=memory_focus, 
                                         guidance=guidance)
    return final_plan, rationale
