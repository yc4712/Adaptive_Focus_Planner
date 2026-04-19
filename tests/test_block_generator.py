from planner.block_generator import (
    format_plan,
    generate_three_block_plan,
    make_block,
)


def test_make_block_returns_expected_dict():
    block = make_block(25, 5, "coding")

    assert block == {
        "focus": 25,
        "break": 5,
        "task": "coding",
    }


def test_generate_three_block_plan_returns_exactly_three_blocks():
    plan = generate_three_block_plan(
        primary_task="coding",
        focus=40,
        break_minutes=10,
    )

    assert isinstance(plan, list)
    assert len(plan) == 3


def test_generate_three_block_plan_has_expected_block_values():
    plan = generate_three_block_plan(
        primary_task="coding",
        focus=40,
        break_minutes=10,
    )

    assert plan[0] == {"focus": 40, "break": 10, "task": "coding"}
    assert plan[1] == {"focus": 30, "break": 5, "task": "email/admin"}
    assert plan[2] == {"focus": 40, "break": 10, "task": "coding"}


def test_generate_three_block_plan_enforces_minimum_second_focus():
    plan = generate_three_block_plan(
        primary_task="reading",
        focus=20,
        break_minutes=5,
    )

    assert len(plan) == 3
    assert plan[1]["focus"] == 15


def test_format_plan_returns_exactly_three_lines():
    plan = generate_three_block_plan(
        primary_task="coding",
        focus=40,
        break_minutes=10,
    )

    formatted = format_plan(plan)
    lines = formatted.splitlines()

    assert len(lines) == 3


def test_format_plan_matches_expected_output():
    plan = generate_three_block_plan(
        primary_task="coding",
        focus=40,
        break_minutes=10,
    )

    formatted = format_plan(plan)

    expected = (
        "Block 1: 40 min focus on coding + 10 min break\n"
        "Block 2: 30 min focus on email/admin + 5 min break\n"
        "Block 3: 40 min focus on coding + 10 min break"
    )

    assert formatted == expected