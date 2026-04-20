from typing import Any, Dict, List, Tuple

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


def validate_plan_response(
    data: Dict[str, Any],
    primary_task: str,
) -> Tuple[List[Dict[str, Any]], str]:
    if "plan" not in data:
        raise ValueError("LLM response missing 'plan'.")
    if "rationale" not in data:
        raise ValueError("LLM response missing 'rationale'.")

    plan = data["plan"]
    rationale = str(data["rationale"]).strip()

    if not isinstance(plan, list) or len(plan) != 3:
        raise ValueError("Plan must contain exactly 3 blocks.")
    if not rationale:
        raise ValueError("Rationale cannot be empty.")

    normalized = normalize_plan(plan)

    first_task = normalized[0]["task"].strip().lower()
    if first_task != primary_task.lower():
        raise ValueError(
            f"First block task '{normalized[0]['task']}'"
            "did not match primary task '{primary_task}'."
        )

    return normalized, rationale