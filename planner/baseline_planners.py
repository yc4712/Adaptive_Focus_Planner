from typing import Dict, List

from utils import DEFAULT_DIFFICULTY, DEFAULT_URGENCY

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
    difficulty: int = DEFAULT_DIFFICULTY,
    urgency: int = DEFAULT_URGENCY,
) -> List[Dict]:
    """
    Baseline C: non-personalized adaptive planner using simple heuristics.
    No user memory, no retrieval, no LLM.

    `time_of_day` is one of WORK_BLOCK_POSITIONS:
      - "first"  : the user's first focus session of the day
      - "middle" : a session somewhere in the middle of their day
      - "late"   : their last work-hours session
      - "night"  : a session after typical work hours

    `difficulty` and `urgency` are 1-5 self-reports. Both nudge the focus
    block longer, but for different reasons -- difficulty because hard work
    benefits from sustained attention, urgency because the user has more
    motivation to push through.
    """
    focus = 25
    break_minutes = 5

    # The "first work block" of the day for high-energy deep work gets the
    # longest sessions, mirroring the proposal's research finding that the
    # first block of the day tends to be the most productive.
    if task_type == "coding" and time_of_day == "first" and energy >= 4:
        focus, break_minutes = 45, 10
    elif task_type == "writing" and energy >= 4:
        focus, break_minutes = 40, 10
    elif task_type == "reading" and energy <= 2:
        focus, break_minutes = 20, 5
    elif task_type == "admin":
        focus, break_minutes = 15, 5
    elif energy == 3:
        focus, break_minutes = 30, 5

    # Difficulty / urgency nudges. We cap the bonus to avoid stacking these
    # to wildly long sessions when energy is also low.
    if difficulty >= 4 and energy >= 3:
        focus += 5
    if urgency >= 4:
        focus += 5
    focus = min(focus, 60)

    if last_outcome == "interrupted":
        focus = max(15, focus - 10)
    elif last_outcome == "extended":
        focus = min(60, focus + 10)
    elif last_outcome == "abandoned":
        focus = max(15, focus - 15)

    return generate_three_block_plan(task_type, focus, break_minutes)