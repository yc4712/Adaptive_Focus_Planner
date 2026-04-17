import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .baseline_planners import rule_based_planner
from .rationale import build_adaptive_rationale


def load_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def get_memory_focus(memory: Dict, user_id: str, task_type: str, time_of_day: str) -> Optional[int]:
    user_memory = memory.get(user_id, {})
    key = f"{task_type}_{time_of_day}"
    return user_memory.get(key)


def retrieve_heuristics(
    heuristics: List[Dict],
    task_type: str,
    energy: int,
    time_of_day: str,
) -> List[str]:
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


def apply_memory_to_plan(plan: List[Dict], memory_focus: Optional[int]) -> List[Dict]:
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


def adaptive_planner(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_path: Path,
    heuristics_path: Path,
) -> Tuple[List[Dict], str]:
    """
    Personalized adaptive planner:
    1. Start from rule-based plan
    2. Adjust using user memory
    3. Add retrieved heuristic guidance
    4. Return plan + rationale
    """
    memory = load_json(memory_path, {})
    heuristics = load_json(heuristics_path, [])

    base_plan = rule_based_planner(task_type, time_of_day, energy, last_outcome)
    memory_focus = get_memory_focus(memory, user_id, task_type, time_of_day)
    guidance = retrieve_heuristics(heuristics, task_type, energy, time_of_day)

    final_plan = apply_memory_to_plan(base_plan, memory_focus)
    rationale = build_adaptive_rationale(
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
        memory_focus=memory_focus,
        guidance=guidance,
    )

    return final_plan, rationale