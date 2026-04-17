import os
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in your environment.")
    return OpenAI(api_key=api_key)


PLAN_SCHEMA: Dict[str, Any] = {
    "name": "focus_plan_response",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "plan": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "focus": {
                            "type": "integer",
                            "minimum": 10,
                            "maximum": 90
                        },
                        "break": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 30
                        },
                        "task": {
                            "type": "string",
                            "minLength": 1
                        }
                    },
                    "required": ["focus", "break", "task"]
                }
            },
            "rationale": {
                "type": "string",
                "minLength": 1
            }
        },
        "required": ["plan", "rationale"]
    }
}


def build_system_prompt() -> str:
    return (
        "You are an adaptive focus planning assistant. "
        "Your task is to create exactly 3 work/break blocks for short-horizon planning. "
        "Prefer realistic schedules, avoid extreme durations, and use the supplied context carefully."
    )


def build_user_prompt(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_summary: Optional[str] = None,
    retrieved_heuristics: Optional[List[str]] = None,
) -> str:
    heuristics = retrieved_heuristics or []
    heuristics_text = "\n".join(f"- {h}" for h in heuristics) if heuristics else "- None"
    memory_text = memory_summary if memory_summary else "None"

    return f"""
Create the next 3 focus/break blocks for this user.

User context:
- user_id: {user_id}
- primary task: {task_type}
- time_of_day: {time_of_day}
- energy: {energy}/5
- last_outcome: {last_outcome}

Personal memory:
{memory_text}

Retrieved productivity guidance:
{heuristics_text}

Requirements:
- Return exactly 3 blocks.
- Prioritize the primary task appropriately.
- Keep the plan realistic.
- Reflect memory and retrieved guidance when present.
- The rationale should briefly explain why the sequence fits the user context.
""".strip()


def normalize_plan(plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for block in plan:
        normalized.append(
            {
                "focus": int(block["focus"]),
                "break": int(block["break"]),
                "task": str(block["task"]).strip(),
            }
        )
    return normalized


def extra_validation(
    plan: List[Dict[str, Any]],
    rationale: str,
    primary_task: str,
) -> Tuple[List[Dict[str, Any]], str]:
    if len(plan) != 3:
        raise ValueError("Plan must contain exactly 3 blocks.")

    if not rationale.strip():
        raise ValueError("Rationale cannot be empty.")

    # Soft guard: first block should usually be the primary task.
    # If not, fail fast so you can inspect bad outputs during dev.
    first_task = plan[0]["task"].strip().lower()
    if first_task != primary_task.lower():
        raise ValueError(
            f"First block task '{plan[0]['task']}' did not match primary task '{primary_task}'."
        )

    return normalize_plan(plan), rationale.strip()


def _generate_structured_plan(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_summary: Optional[str],
    retrieved_heuristics: Optional[List[str]],
    model: str = "gpt-4.1-mini",
) -> Tuple[List[Dict[str, Any]], str]:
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
                    memory_summary=memory_summary,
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

    message = response.choices[0].message

    if getattr(message, "refusal", None):
        raise ValueError(f"Model refused structured output: {message.refusal}")

    parsed = message.content
    if isinstance(parsed, str):
        # In some SDK setups, content may still arrive as text.
        # If that happens for you, switch this to json.loads(parsed).
        raise ValueError(
            "Expected structured JSON output, but got plain text content. "
            "Check your SDK version and response handling."
        )

    # Fallback-friendly extraction for SDK object/dict variants
    if hasattr(message, "parsed") and message.parsed:
        data = message.parsed
    else:
        # Some SDKs return the JSON as text content even with json_schema.
        # If needed, inspect response.choices[0].message in your environment.
        raise ValueError(
            "Structured parsed payload not found on the response message. "
            "Inspect the SDK response object and adjust extraction."
        )

    plan = data["plan"]
    rationale = data["rationale"]
    return extra_validation(plan, rationale, task_type)


def build_memory_summary(
    user_id: str,
    task_type: str,
    time_of_day: str,
    memory_focus: Optional[int],
) -> Optional[str]:
    if memory_focus is None:
        return None

    return (
        f"User {user_id} has a stored preference that "
        f"{task_type} during {time_of_day} often works best "
        f"with about {memory_focus} minutes of focus time."
    )


def generate_generic_llm_plan(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    model: str = "gpt-4.1-mini",
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Generic LLM baseline:
    - no user memory
    - no retrieved heuristics
    """
    return _generate_structured_plan(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
        memory_summary=None,
        retrieved_heuristics=[],
        model=model,
    )


def generate_personalized_llm_plan(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_focus: Optional[int],
    retrieved_heuristics: Optional[List[str]],
    model: str = "gpt-4.1-mini",
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Personalized LLM planner:
    - includes user memory summary
    - includes retrieved heuristics
    """
    memory_summary = build_memory_summary(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        memory_focus=memory_focus,
    )

    return _generate_structured_plan(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
        memory_summary=memory_summary,
        retrieved_heuristics=retrieved_heuristics or [],
        model=model,
    )