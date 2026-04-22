from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from config import HEURISTICS_PATH, MEMORY_PATH
from planner.adaptive_planner import adaptive_planner

from .client import get_openai_client
from .schemas import PLAN_SCHEMA, validate_plan_response


def build_system_prompt() -> str:
    return (
        "You are an adaptive personalized focus-planning assistant. "
        "Create exactly 3 realistic work/break blocks for short-horizon planning. "
        "Use personal memory and retrieved productivity guidance when provided."
    )


def build_memory_summary(
    user_id: str,
    task_type: str,
    time_of_day: str,
    memory_focus: Optional[int],
) -> str:
    if memory_focus is None:
        return "No matching personal memory found."

    return (
        f"User {user_id} has a stored preference indicating that "
        f"{task_type} during {time_of_day} often works well with about "
        f"{memory_focus} minutes of focus time."
    )


def build_user_prompt(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_focus: Optional[int],
    retrieved_heuristics: List[str],
) -> str:
    memory_summary = build_memory_summary(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        memory_focus=memory_focus,
    )

    if retrieved_heuristics:
        heuristics_text = "\n".join(f"- {h}" for h in retrieved_heuristics)  
    else:
        heuristics_text = "- None"

    return f"""
Create the next 3 focus/break blocks for this user.

User context:
- user_id: {user_id}
- primary task: {task_type}
- time_of_day: {time_of_day}
- energy: {energy}/5
- last_outcome: {last_outcome}

Personal memory:
{memory_summary}

Retrieved productivity guidance:
{heuristics_text}

Constraints:
- Return exactly 3 blocks.
- Keep the schedule realistic and personalized.
- The first block should be the primary task.
- Use memory and retrieved guidance when they are available.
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


def generate_personalized_llm_plan(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_focus: Optional[int],
    retrieved_heuristics: List[str],
    model: str = "gpt-4.1-mini",
) -> Tuple[List[Dict[str, Any]], str]:
    try:
        client = get_openai_client()

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": build_system_prompt()},
                {
                    "role": "user",
                    "content": build_user_prompt(
                        user_id=user_id,
                        task_type=task_type,
                        time_of_day=time_of_day,
                        energy=energy,
                        last_outcome=last_outcome,
                        memory_focus=memory_focus,
                        retrieved_heuristics=retrieved_heuristics,
                    ),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": PLAN_SCHEMA,
            },
            temperature=0.2,
        )

        data = _extract_structured_data(response)
        return validate_plan_response(data, task_type)
    except Exception:
        plan, rationale = adaptive_planner(
            user_id,
            task_type,
            time_of_day,
            energy,
            last_outcome,
            MEMORY_PATH,
            HEURISTICS_PATH,
        )
        return (
            plan,
            rationale
            + "\nLLM fallback: used the deterministic personalized planner "
            "because the LLM client or API response was unavailable.",
        )