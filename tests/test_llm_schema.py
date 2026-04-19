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