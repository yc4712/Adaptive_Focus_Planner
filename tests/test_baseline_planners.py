from planner.baseline_planners import (
    fixed_long_focus,
    fixed_pomodoro,
    rule_based_planner,
)


def test_fixed_pomodoro_returns_exactly_three_blocks():
    plan = fixed_pomodoro("coding")

    assert isinstance(plan, list)
    assert len(plan) == 3
    assert plan == [
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 5, "task": "coding"},
        {"focus": 25, "break": 15, "task": "coding"},
    ]


def test_fixed_long_focus_returns_exactly_three_blocks():
    plan = fixed_long_focus("writing")

    assert isinstance(plan, list)
    assert len(plan) == 3
    assert plan == [
        {"focus": 50, "break": 10, "task": "writing"},
        {"focus": 50, "break": 10, "task": "writing"},
        {"focus": 50, "break": 20, "task": "writing"},
    ]


def test_rule_based_planner_returns_exactly_three_blocks():
    plan = rule_based_planner(
        task_type="coding",
        time_of_day="morning",
        energy=4,
        last_outcome="completed",
    )

    assert isinstance(plan, list)
    assert len(plan) == 3


def test_rule_based_planner_coding_morning_high_energy_uses_45_10():
    plan = rule_based_planner(
        task_type="coding",
        time_of_day="morning",
        energy=4,
        last_outcome="completed",
    )

    assert plan[0]["focus"] == 45
    assert plan[0]["break"] == 10
    assert plan[2]["focus"] == 45
    assert plan[2]["break"] == 10


def test_rule_based_planner_interrupted_reduces_focus():
    plan = rule_based_planner(
        task_type="coding",
        time_of_day="morning",
        energy=4,
        last_outcome="interrupted",
    )

    assert len(plan) == 3
    assert plan[0]["focus"] == 35
    assert plan[2]["focus"] == 35