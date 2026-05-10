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
    """Backwards-compatible mode: no evidence count means alpha=1.0,
    so memory_focus fully replaces blocks 1 and 3 (the original behavior)."""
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


def test_apply_memory_to_plan_skips_override_when_evidence_below_one():
    """With <1 weighted session, memory should not nudge the plan at all.

    The eval harness showed that recommending a per-cell estimate built
    from fractional evidence actively hurts -- a single bad session
    pulls the estimate way off the user's true capacity.
    """
    base_plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]

    # evidence below the floor -> plan should be unchanged
    updated = apply_memory_to_plan(base_plan, memory_focus=50, evidence_count=0.5)
    assert updated[0]["focus"] == base_plan[0]["focus"]
    assert updated[2]["focus"] == base_plan[2]["focus"]


def test_apply_memory_to_plan_blends_softly_with_some_evidence():
    """With ~1.5 weighted sessions, alpha=0.35 -- block 1 should land
    between the base plan's 25 and the memory's 50 (closer to base)."""
    base_plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]

    updated = apply_memory_to_plan(base_plan, memory_focus=50, evidence_count=1.5)
    # 0.65 * 25 + 0.35 * 50 = 16.25 + 17.5 = 33.75 -> round to 35
    assert updated[0]["focus"] == 35


def test_apply_memory_to_plan_strong_evidence_trusts_memory_with_fatigue():
    """With plenty of evidence (alpha=0.85) and a session log, block 3
    should be ~5 minutes shorter than block 1 to account for fatigue."""
    base_plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 15, "break": 5, "task": "email/admin"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]

    updated = apply_memory_to_plan(base_plan, memory_focus=50, evidence_count=5.0)
    # block 1: 0.15 * 25 + 0.85 * 50 = 46.25 -> 45
    assert updated[0]["focus"] == 45
    # block 3: target is memory - 5 = 45; 0.15 * 25 + 0.85 * 45 = 42 -> 40
    assert updated[2]["focus"] == 40
    # block 3 should be < block 1 (fatigue)
    assert updated[2]["focus"] < updated[0]["focus"]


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