"""Tests for planner.replanning_agent.

Covers the round-8 features:
  - interruption-as-break absorption
  - energy decay across a focus block
  - time-of-day drift after a completed block
  - light-touch revision when the user mostly hit target
  - hardcoded full revision after interruption/extension
"""

from planner.replanning_agent import (
    FirstBlockFeedback,
    advance_time_of_day,
    estimate_post_block_energy,
    light_touch_revise,
    revise_plan_hardcoded,
)


def test_first_block_feedback_hit_target_small_completed():
    fb = FirstBlockFeedback(
        recommended_focus=30,
        actual_sustainable_focus=32,
        outcome="completed",
    )
    assert fb.hit_target


def test_first_block_feedback_hit_target_false_for_interrupted():
    fb = FirstBlockFeedback(
        recommended_focus=30,
        actual_sustainable_focus=30,
        outcome="interrupted",
    )
    assert not fb.hit_target


def test_first_block_feedback_break_absorbed_only_when_interrupted():
    fb_ext = FirstBlockFeedback(
        recommended_focus=30, actual_sustainable_focus=35,
        outcome="extended", interruption_minutes=10,
    )
    assert fb_ext.break_absorbed_minutes == 0
    fb_int = FirstBlockFeedback(
        recommended_focus=30, actual_sustainable_focus=22,
        outcome="interrupted", interruption_minutes=12,
    )
    assert fb_int.break_absorbed_minutes == 12


def test_estimate_post_block_energy_decays_after_long_block():
    e = estimate_post_block_energy(
        starting_energy=4, recommended_focus=50, difficulty=3,
    )
    assert e == 3  # one drop for the long block


def test_estimate_post_block_energy_compounds_long_and_hard():
    e = estimate_post_block_energy(
        starting_energy=5, recommended_focus=50, difficulty=4,
    )
    assert e == 3  # -1 long, -1 hard


def test_estimate_post_block_energy_floor_at_1():
    e = estimate_post_block_energy(
        starting_energy=1, recommended_focus=60, difficulty=5,
    )
    assert e == 1


def test_advance_time_of_day_one_block():
    assert advance_time_of_day("first", 1) == "middle"
    assert advance_time_of_day("middle", 1) == "late"


def test_advance_time_of_day_caps_at_night():
    assert advance_time_of_day("late", 1) == "night"
    assert advance_time_of_day("night", 5) == "night"


def test_light_touch_revise_absorbs_break_after_long_interruption():
    feedback = FirstBlockFeedback(
        recommended_focus=30,
        actual_sustainable_focus=22,
        outcome="interrupted",
        interruption_minutes=12,
    )
    remaining = [
        {"focus": 25, "break": 10, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]
    revised = light_touch_revise(remaining, feedback)
    # 10 - 12 = -2, clamped to 0
    assert revised[0]["break"] == 0


def test_light_touch_revise_extended_nudges_focus_up():
    feedback = FirstBlockFeedback(
        recommended_focus=25,
        actual_sustainable_focus=30,
        outcome="extended",
    )
    remaining = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]
    revised = light_touch_revise(remaining, feedback)
    assert revised[0]["focus"] == 30  # bumped to match the user's actual


def test_revise_plan_hardcoded_caps_after_interruption():
    feedback = FirstBlockFeedback(
        recommended_focus=50,
        actual_sustainable_focus=22,
        outcome="interrupted",
        interruption_minutes=10,
    )
    plan = [
        {"focus": 50, "break": 10, "task": "coding"},
        {"focus": 50, "break": 10, "task": "coding"},
        {"focus": 50, "break": 15, "task": "coding"},
    ]
    revised = revise_plan_hardcoded(plan, feedback)
    # focus capped at actual=22
    assert all(b["focus"] == 22 for b in revised)
    # block immediately after the interruption gets break trimmed
    assert revised[0]["break"] == 0


def test_revise_plan_hardcoded_extended_bumps_focus_up():
    feedback = FirstBlockFeedback(
        recommended_focus=25,
        actual_sustainable_focus=40,
        outcome="extended",
    )
    plan = [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
    ]
    revised = revise_plan_hardcoded(plan, feedback)
    assert all(b["focus"] == 40 for b in revised)
