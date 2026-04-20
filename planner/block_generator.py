from typing import Dict, List


def make_block(focus: int, break_minutes: int, task: str) -> Dict:
    return {
        "focus": int(focus),
        "break": int(break_minutes),
        "task": task,
    }


def generate_three_block_plan(primary_task: str, focus: int, break_minutes: int) -> List[Dict]:
    """
    Create a simple 3-block short-horizon plan.

    Block 1: main task
    Block 2: lighter admin block
    Block 3: return to main task
    """
    second_focus = max(15, focus - 10)
    second_break = 5

    return [
        make_block(focus, break_minutes, primary_task),
        make_block(second_focus, second_break, "email/admin"),
        make_block(focus, break_minutes, primary_task),
    ]


def format_plan(plan: List[Dict]) -> str:
    """
    Convert a plan into readable text for Gradio output.
    """
    lines = []
    for i, block in enumerate(plan, start=1):
        lines.append(
            f"Block {i}: {block['focus']} min focus on {block['task']} + {block['break']} min break"
        )
    return "\n".join(lines)