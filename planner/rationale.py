from typing import List, Optional


def build_rule_based_rationale(
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
) -> str:
    return (
        f"Planner used simple adaptive rules based on task='{task_type}', "
        f"time_of_day='{time_of_day}', energy={energy}/5, "
        f"and last_outcome='{last_outcome}'."
    )


def build_adaptive_rationale(
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_focus: Optional[int],
    guidance: List[str],
) -> str:
    parts = [
        f"Task type is '{task_type}', time of day is '{time_of_day}', and energy is {energy}/5.",
        f"Last session outcome was '{last_outcome}', "
        "so the planner adjusted block intensity accordingly.",
    ]

    if memory_focus is not None:
        parts.append(
            f"Personal memory found a preferred {task_type} focus length of "
            f"{memory_focus} minutes for this time of day."
        )
    else:
        parts.append("No matching personal memory was found, so default adaptive rules were used.")

    if guidance:
        parts.append("Retrieved planning guidance: " + " | ".join(guidance))

    return "\n".join(parts)