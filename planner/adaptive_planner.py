from __future__ import annotations

from pathlib import Path
from typing import Any

from memory.memory_updater import OUTCOME_WEIGHTS, _recency_weight, memory_evidence_count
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




def estimate_focus_from_session_log(
    session_log_path: Path,
    user_id: str,
    task_type: str,
    time_of_day: str,
) -> tuple[int | None, float]:
    """Estimate focus from the user's logs with graceful fallback.

    Priority:
      1. exact task + time_of_day
      2. same task across other times
      3. same time_of_day across other tasks

    This lets the personalized planner learn earlier than waiting for repeated
    observations of the exact same cell.
    """
    logs = load_json(session_log_path, [])
    buckets: list[list[tuple[int, float]]] = [[], [], []]

    for log in logs:
        if log.get("user_id") != user_id:
            continue
        actual = log.get("actual_sustainable_focus")
        if actual is None:
            continue

        outcome_weight = OUTCOME_WEIGHTS.get(log.get("outcome", "completed"), 0.0)
        if outcome_weight <= 0:
            continue
        weight = outcome_weight * _recency_weight(log.get("timestamp"))

        same_task = log.get("task_type") == task_type
        same_time = log.get("time_of_day") == time_of_day
        if same_task and same_time:
            buckets[0].append((int(actual), weight))
        elif same_task:
            buckets[1].append((int(actual), weight * 0.50))
        elif same_time:
            buckets[2].append((int(actual), weight * 0.30))

    for entries in buckets:
        total_weight = sum(w for _, w in entries)
        if total_weight >= 0.5:
            estimate = round(sum(v * w for v, w in entries) / total_weight)
            return int(estimate), total_weight

    return None, 0.0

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


def _round_to_nearest_5(minutes: float) -> int:
    return int(round(minutes / 5) * 5)


def _memory_blend_weight(evidence_count: float | None) -> float:
    """Return how much to trust personal memory.

    Backwards compatibility: if we do not have a session log, keep the old
    behavior and fully trust the structured memory value. In evaluation/demo
    flows, pass ``session_log_path`` to make personalization confidence-aware.
    """
    if evidence_count is None:
        return 1.0
    if evidence_count < 1.0:
        return 0.0
    if evidence_count < 2.0:
        return 0.35
    if evidence_count < 4.0:
        return 0.60
    return 0.85


def apply_memory_to_plan(
    plan: list[dict[str, Any]],
    memory_focus: int | None,
    evidence_count: float | None = None,
) -> list[dict[str, Any]]:
    """Blend personal memory into the base plan instead of hard-overriding it.

    A single noisy session should not completely replace the rule-based plan.
    As evidence accumulates, the planner increasingly trusts the user's learned
    focus length. Block 3 is made slightly shorter than block 1 to account for
    fatigue across a short-horizon plan.
    """
    if memory_focus is None:
        return plan

    updated = [dict(block) for block in plan]
    alpha = _memory_blend_weight(evidence_count)
    if alpha <= 0:
        return updated

    memory_focus = max(15, min(60, int(memory_focus)))

    if len(updated) >= 1:
        base_focus = int(updated[0].get("focus", 25))
        blended_focus = _round_to_nearest_5(
            (1 - alpha) * base_focus + alpha * memory_focus
        )
        updated[0]["focus"] = max(15, min(60, blended_focus))
        if updated[0]["focus"] >= 40:
            updated[0]["break"] = max(int(updated[0].get("break", 5)), 10)

    if len(updated) >= 3:
        base_focus = int(updated[2].get("focus", updated[0]["focus"]))
        # Keep old exact behavior when no evidence count is supplied, so direct
        # calls and existing tests remain backwards-compatible. When a session
        # log is available, make the later block slightly more conservative to
        # account for fatigue across the 3-block horizon.
        target_memory_focus = memory_focus if evidence_count is None else max(15, memory_focus - 5)
        blended_focus = _round_to_nearest_5(
            (1 - alpha) * base_focus + alpha * target_memory_focus
        )
        updated[2]["focus"] = max(15, min(60, blended_focus))
        if updated[2]["focus"] >= 40:
            updated[2]["break"] = max(int(updated[2].get("break", 5)), 10)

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
    # High-energy guidance is already represented in rule_based_planner. Do not
    # blindly raise every high-energy session to 40+ minutes here; that caused
    # the personalized planner to overshoot low-capacity users.
    if any(h in joined for h in HIGH_ENERGY_HINTS) and energy >= 4:
        for idx in (0, 2):
            if idx < len(updated) and updated[idx]['focus'] >= 40:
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
    session_log_path: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    memory = load_json(memory_path, {})
    heuristics = load_json(heuristics_path, [])
    base_plan = rule_based_planner(task_type, time_of_day, energy, last_outcome)
    memory_focus = get_memory_focus(memory, user_id, task_type, time_of_day)
    evidence_count = None
    if session_log_path is not None:
        evidence_count = memory_evidence_count(
            session_log_path, user_id, task_type, time_of_day
        )
        # If there is no exact structured memory yet, use a conservative
        # session-log estimate from related observations for earlier learning.
        if memory_focus is None:
            memory_focus, evidence_count = estimate_focus_from_session_log(
                session_log_path, user_id, task_type, time_of_day
            )

    guidance = retrieve_heuristics(heuristics, task_type, energy, time_of_day)
    final_plan = apply_retrieved_guidance_to_plan(base_plan, guidance, task_type, energy)
    final_plan = apply_memory_to_plan(final_plan, memory_focus, evidence_count)
    rationale = build_adaptive_rationale(task_type=task_type, 
                                         time_of_day=time_of_day, 
                                         energy=energy, 
                                         last_outcome=last_outcome, 
                                         memory_focus=memory_focus, 
                                         guidance=guidance)
    return final_plan, rationale
