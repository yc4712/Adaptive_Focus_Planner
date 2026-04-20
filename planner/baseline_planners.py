from typing import Dict, List

from .block_generator import generate_three_block_plan


def fixed_pomodoro(task_type: str) -> List[Dict]:
    """
    Baseline A: classic Pomodoro 25/5
    """
    return [
        {"focus": 25, "break": 5, "task": task_type},
        {"focus": 25, "break": 5, "task": task_type},
        {"focus": 25, "break": 15, "task": task_type},
    ]


def fixed_long_focus(task_type: str) -> List[Dict]:
    """
    Baseline B: fixed longer interval 50/10
    """
    return [
        {"focus": 50, "break": 10, "task": task_type},
        {"focus": 50, "break": 10, "task": task_type},
        {"focus": 50, "break": 20, "task": task_type},
    ]


def rule_based_planner(
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
) -> List[Dict]:
    """
    Baseline C: non-personalized adaptive planner using simple heuristics.
    No user memory, no retrieval, no LLM.
    """
    focus = 25
    break_minutes = 5

    if task_type == "coding" and time_of_day == "morning" and energy >= 4:
        focus, break_minutes = 45, 10
    elif task_type == "writing" and energy >= 4:
        focus, break_minutes = 40, 10
    elif task_type == "reading" and energy <= 2:
        focus, break_minutes = 20, 5
    elif task_type == "admin":
        focus, break_minutes = 15, 5
    elif energy == 3:
        focus, break_minutes = 30, 5

    if last_outcome == "interrupted":
        focus = max(15, focus - 10)
    elif last_outcome == "extended":
        focus = min(60, focus + 10)
    elif last_outcome == "abandoned":
        focus = max(15, focus - 15)

    return generate_three_block_plan(task_type, focus, break_minutes)