import pytest

from llm.schemas import PLAN_SCHEMA, normalize_plan, validate_plan_response


def test_plan_schema_requires_exactly_three_blocks():
    assert PLAN_SCHEMA["schema"]["properties"]["plan"]["minItems"] == 3
    assert PLAN_SCHEMA["schema"]["properties"]["plan"]["maxItems"] == 3


def test_normalize_plan_converts_types():
    raw_plan = [
        {"focus": "25", "break": "5", "task": " coding "},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": "30", "break": "10", "task": "coding"},
    ]

    normalized = normalize_plan(raw_plan)

    assert normalized == [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 30, "break": 10, "task": "coding"},
    ]


def test_validate_plan_response_accepts_valid_data():
    data = {
        "plan": [
            {"focus": 25, "break": 5, "task": "coding"},
            {"focus": 15, "break": 5, "task": "email/admin"},
            {"focus": 25, "break": 5, "task": "coding"},
        ],
        "rationale": "This fits your task and energy.",
    }

    plan, rationale = validate_plan_response(data, primary_task="coding")

    assert len(plan) == 3
    assert rationale == "This fits your task and energy."


def test_validate_plan_response_rejects_wrong_first_task():
    data = {
        "plan": [
            {"focus": 25, "break": 5, "task": "writing"},
            {"focus": 15, "break": 5, "task": "email/admin"},
            {"focus": 25, "break": 5, "task": "writing"},
        ],
        "rationale": "This fits your task and energy.",
    }

    with pytest.raises(ValueError, match="did not match primary task"):
        validate_plan_response(data, primary_task="coding")


def test_validate_plan_response_rejects_wrong_number_of_blocks():
    data = {
        "plan": [
            {"focus": 25, "break": 5, "task": "coding"},
            {"focus": 15, "break": 5, "task": "email/admin"},
        ],
        "rationale": "This fits your task and energy.",
    }

    with pytest.raises(ValueError, match="exactly 3 blocks"):
        validate_plan_response(data, primary_task="coding")


def test_validate_plan_response_accepts_qualified_task_name():
    """LLM may return 'reading session' or 'deep reading' for a primary
    task of 'reading'. Don't fall back to the deterministic planner over
    a label mismatch."""
    data = {
        "plan": [
            {"focus": 25, "break": 5, "task": "reading session"},
            {"focus": 15, "break": 5, "task": "break"},
            {"focus": 25, "break": 5, "task": "reading"},
        ],
        "rationale": "ok",
    }

    plan, _ = validate_plan_response(data, primary_task="reading")
    # Block 1's task is canonicalized to the primary name.
    assert plan[0]["task"] == "reading"


def test_validate_plan_response_still_rejects_unrelated_task():
    """The tolerant match should still catch genuine mismatches."""
    data = {
        "plan": [
            {"focus": 25, "break": 5, "task": "writing"},
            {"focus": 15, "break": 5, "task": "writing"},
            {"focus": 25, "break": 5, "task": "writing"},
        ],
        "rationale": "ok",
    }

    with pytest.raises(ValueError, match="did not match primary task"):
        validate_plan_response(data, primary_task="reading")


def test_validate_plan_response_canonicalizes_first_task():
    """Even when the LLM uses synonyms, downstream code sees the
    primary task name on block 1."""
    data = {
        "plan": [
            {"focus": 50, "break": 10, "task": "deep coding"},
            {"focus": 30, "break": 5, "task": "code review"},
            {"focus": 30, "break": 10, "task": "coding"},
        ],
        "rationale": "ok",
    }

    plan, _ = validate_plan_response(data, primary_task="coding")
    assert plan[0]["task"] == "coding"
    # blocks 2-3 keep their original phrasing
    assert plan[1]["task"] == "code review"