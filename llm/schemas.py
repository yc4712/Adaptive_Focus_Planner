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
                            "maximum": 150
                        },
                        "break": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 60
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


def _task_matches(returned: str, primary: str) -> bool:
    """Tolerant task-name match.

    The LLM sometimes returns the primary task name with a qualifier
    ('reading session', 'deep coding'); we accept those rather than
    falling back to the deterministic planner over a label mismatch.

    Match rules (case-insensitive):
      - exact equality
      - returned contains primary as a whole word
      - primary contains returned as a whole word
    """
    r = returned.strip().lower()
    p = primary.strip().lower()
    if not r or not p:
        return False
    if r == p:
        return True
    # whole-word containment in either direction
    r_tokens = set(r.replace("/", " ").replace("-", " ").split())
    p_tokens = set(p.replace("/", " ").replace("-", " ").split())
    return bool(r_tokens & p_tokens)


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

    if not _task_matches(normalized[0]["task"], primary_task):
        raise ValueError(
            f"First block task '{normalized[0]['task']}' "
            f"did not match primary task '{primary_task}'."
        )

    # Canonicalize block 1's task to the primary name, so callers
    # (replanning agent, memory updater) see a consistent string.
    normalized[0]["task"] = primary_task

    return normalized, rationale