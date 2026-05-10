"""Tests for llm.plan_validator -- structural validation of LLM plans.

The validator's bounds must match the schema's bounds. The bug we hit
in production was that the schema was bumped to allow focus 10..150 and
break 0..60, but the validator still hardcoded 5..90 and 0..30, so the
LLM correctly returned a plan the schema accepted but the validator
rejected, sending us into the deterministic-fallback path.
"""

from llm.plan_validator import validate_plan


def test_validator_accepts_long_focus_block():
    """120-min focus block should be valid (was rejected before the fix)."""
    plan = [
        {"focus": 120, "break": 25, "task": "writing"},
        {"focus": 90, "break": 20, "task": "writing"},
        {"focus": 60, "break": 15, "task": "writing"},
    ]
    result = validate_plan(plan, primary_task="writing", difficulty=3)
    assert result.is_valid, f"Expected valid, got: {result.blocking_issues}"


def test_validator_accepts_long_break():
    """45-min break should be valid for a 120-min focus block."""
    plan = [
        {"focus": 120, "break": 35, "task": "reading"},
        {"focus": 60, "break": 15, "task": "reading"},
        {"focus": 30, "break": 10, "task": "reading"},
    ]
    result = validate_plan(plan, primary_task="reading", difficulty=3)
    assert result.is_valid, f"Expected valid, got: {result.blocking_issues}"


def test_validator_rejects_focus_below_minimum():
    plan = [
        {"focus": 5, "break": 5, "task": "coding"},  # below 10
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]
    result = validate_plan(plan, primary_task="coding")
    assert not result.is_valid


def test_validator_rejects_focus_above_maximum():
    plan = [
        {"focus": 200, "break": 30, "task": "coding"},  # above 150
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]
    result = validate_plan(plan, primary_task="coding")
    assert not result.is_valid


def test_validator_rejects_break_above_maximum():
    plan = [
        {"focus": 25, "break": 90, "task": "coding"},  # above 60
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]
    result = validate_plan(plan, primary_task="coding")
    assert not result.is_valid


def test_validator_break_in_range_for_long_focus():
    """A 100-min focus block with a 25-min break should be valid -- the
    expected_break_range was extended to cover long blocks."""
    plan = [
        {"focus": 100, "break": 25, "task": "writing"},
        {"focus": 60, "break": 15, "task": "writing"},
        {"focus": 30, "break": 12, "task": "writing"},
    ]
    result = validate_plan(plan, primary_task="writing", difficulty=3)
    assert result.is_valid, f"Expected valid, got: {result.blocking_issues}"
