from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from planner.baseline_planners import rule_based_planner

from .client import get_openai_client
from .schemas import PLAN_SCHEMA, validate_plan_response


def build_system_prompt() -> str:
    return (
        "You are a focus-planning assistant. "
        "Create exactly 3 realistic work/break blocks for short-horizon planning. "
        "Keep durations practical and prioritize the user's main task first."
    )


def build_user_prompt(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
) -> str:
    return f"""
Create the next 3 focus/break blocks for this user.

User context:
- user_id: {user_id}
- primary task: {task_type}
- time_of_day: {time_of_day}
- energy: {energy}/5
- last_outcome: {last_outcome}

Constraints:
- Return exactly 3 blocks.
- Keep the schedule realistic.
- The first block should be the primary task.
- Do not use personal memory or retrieved heuristics.
- Include a short rationale.
""".strip()


def _extract_structured_data(response) -> Dict[str, Any]:
    message = response.choices[0].message

    if getattr(message, "refusal", None):
        raise ValueError(f"Model refusal: {message.refusal}")

    if hasattr(message, "parsed") and message.parsed:
        return message.parsed

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return json.loads(content)

    if isinstance(content, list):
        collected = []
        for item in content:
            if hasattr(item, "text") and item.text:
                collected.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                collected.append(item["text"])
        if collected:
            return json.loads("".join(collected))

    raise ValueError("Could not extract structured JSON from the model response.")


def generate_generic_llm_plan(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    model: str = "gpt-4.1-mini",
) -> Tuple[List[Dict[str, Any]], str]:
    try:
        client = get_openai_client()
        response = client.chat.completions.create(model=model, 
                                                  messages=[{'role': 'system', 
                                                             'content': build_system_prompt()}, 
                                                            {'role': 'user', 
                                                             'content': 
                                                             build_user_prompt(user_id, 
                                                                                task_type, 
                                                                                time_of_day, 
                                                                                energy, 
                                                                                last_outcome)}], 
                                                            response_format={'type': 'json_schema', 
                                                                             'json_schema': 
                                                                             PLAN_SCHEMA}, 
                                                                             temperature=0.2)
        data = _extract_structured_data(response)
        return validate_plan_response(data, task_type)
    except Exception:
        return rule_based_planner(task_type, time_of_day, energy, last_outcome), 
    'Fallback generic planner used rule-based scheduling '
    'because the LLM client or API response was unavailable.'