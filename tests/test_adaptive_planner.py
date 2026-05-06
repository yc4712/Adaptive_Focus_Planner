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
            "coding_first": 50,
        }
    }

    result = get_memory_focus(memory, "user_1", "coding", "first")
    assert result == 50


def test_retrieve_heuristics_returns_up_to_three_matches():
    heuristics = [
        {"text": "Use longer blocks in the first.", "tags": ["coding", "first"]},
        {"text": "High energy supports deep work.", "tags": ["high_energy"]},
        {"text": "Protect early focus.", "tags": ["first"]},
        {"text": "This should be truncated away.", "tags": ["coding"]},
    ]

    result = retrieve_heuristics(
        heuristics=heuristics,
        task_type="coding",
        energy=4,
        time_of_day="first",
    )

    assert isinstance(result, list)
    assert len(result) == 3


def test_apply_memory_to_plan_updates_first_and_third_blocks():
    """With sufficient evidence, memory_focus replaces the focus blocks."""
    base_plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]

    updated = apply_memory_to_plan(base_plan, memory_focus=50, evidence=5.0)

    assert updated[0]["focus"] == 50
    assert updated[0]["break"] == 10
    assert updated[1] == {"focus": 15, "break": 5, "task": "email/admin"}
    assert updated[2]["focus"] == 50
    assert updated[2]["break"] == 10


def test_apply_memory_to_plan_skips_override_when_evidence_low():
    """Memory should NOT override the rule-based plan with too few sessions.

    The eval harness showed that recommending the per-cell mean with
    only 1-2 sessions actively hurts -- a single bad session pulls the
    estimate way off. Below MIN_EVIDENCE_FOR_OVERRIDE (3.0) we keep
    the rule-based defaults.
    """
    base_plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]

    # evidence below the threshold -> plan should be unchanged
    updated = apply_memory_to_plan(base_plan, memory_focus=50, evidence=1.5)
    assert updated == base_plan


def test_adaptive_planner_returns_plan_and_rationale():
    plan, rationale = adaptive_planner(
        user_id="user_1",
        task_type="coding",
        time_of_day="first",
        energy=4,
        last_outcome="completed",
        memory_path=Path("data/sample_user.json"),
        heuristics_path=Path("data/heuristics.json"),
    )

    assert isinstance(plan, list)
    assert len(plan) == 3
    assert isinstance(rationale, str)
    assert rationale.strip() != ""