from pathlib import Path

from planner.adaptive_planner import (
    adaptive_planner,
    apply_memory_to_plan,
    get_memory_focus,
    load_json,
    retrieve_heuristics,
)


def test_load_json_returns_default_for_missing_file():
    data = load_json(Path("does_not_exist.json"), default={})
    assert data == {}


def test_get_memory_focus_returns_expected_value():
    memory = {
        "user_1": {
            "coding_morning": 50,
        }
    }

    result = get_memory_focus(memory, "user_1", "coding", "morning")
    assert result == 50


def test_retrieve_heuristics_returns_up_to_three_matches():
    heuristics = [
        {"text": "Use longer blocks in the morning.", "tags": ["coding", "morning"]},
        {"text": "High energy supports deep work.", "tags": ["high_energy"]},
        {"text": "Protect early focus.", "tags": ["morning"]},
        {"text": "This should be truncated away.", "tags": ["coding"]},
    ]

    result = retrieve_heuristics(
        heuristics=heuristics,
        task_type="coding",
        energy=4,
        time_of_day="morning",
    )

    assert isinstance(result, list)
    assert len(result) == 3


def test_apply_memory_to_plan_updates_first_and_third_blocks():
    base_plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]

    updated = apply_memory_to_plan(base_plan, memory_focus=50)

    assert updated[0]["focus"] == 50
    assert updated[0]["break"] == 10
    assert updated[1] == {"focus": 15, "break": 5, "task": "email/admin"}
    assert updated[2]["focus"] == 50
    assert updated[2]["break"] == 10


def test_adaptive_planner_returns_plan_and_rationale():
    plan, rationale = adaptive_planner(
        user_id="user_1",
        task_type="coding",
        time_of_day="morning",
        energy=4,
        last_outcome="completed",
        memory_path=Path("data/sample_user.json"),
        heuristics_path=Path("data/heuristics.json"),
    )

    assert isinstance(plan, list)
    assert len(plan) == 3
    assert isinstance(rationale, str)
    assert rationale.strip() != ""