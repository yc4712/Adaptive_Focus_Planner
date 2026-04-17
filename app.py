import gradio as gr

from planner import fixed_pomodoro, fixed_long_focus, rule_based_planner, adaptive_planner
from planner.block_generator import format_plan
from config import MEMORY_PATH, HEURISTICS_PATH


def run_all_planners(user_id: str, task_type: str, time_of_day: str, energy: int, last_outcome: str):
    plan_fixed_25 = fixed_pomodoro(task_type)
    plan_fixed_50 = fixed_long_focus(task_type)
    plan_rule_based = rule_based_planner(task_type, time_of_day, energy, last_outcome)
    plan_adaptive, rationale = adaptive_planner(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
        memory_path=MEMORY_PATH,
        heuristics_path=HEURISTICS_PATH, 
    )

    return (
        format_plan(plan_fixed_25),
        format_plan(plan_fixed_50),
        format_plan(plan_rule_based),
        format_plan(plan_adaptive),
        rationale,
    )


with gr.Blocks() as demo:
    gr.Markdown("# Adaptive Focus Planner")
    gr.Markdown(
        "Compare fixed baselines, a rule-based planner, and a personalized adaptive planner."
    )

    with gr.Row():
        user_id = gr.Dropdown(
            choices=["u1", "u2", "new_user"],
            value="u1",
            label="User ID",
        )
        task_type = gr.Dropdown(
            choices=["coding", "writing", "reading", "admin"],
            value="coding",
            label="Task Type",
        )

    with gr.Row():
        time_of_day = gr.Dropdown(
            choices=["morning", "afternoon", "evening"],
            value="morning",
            label="Time of Day",
        )
        energy = gr.Slider(
            minimum=1,
            maximum=5,
            step=1,
            value=4,
            label="Energy Level",
        )

    last_outcome = gr.Dropdown(
        choices=["completed", "interrupted", "extended", "abandoned"],
        value="completed",
        label="Last Session Outcome",
    )

    run_button = gr.Button("Generate Plan")

    fixed_25_output = gr.Textbox(label="Baseline A: Fixed 25/5", lines=6)
    fixed_50_output = gr.Textbox(label="Baseline B: Fixed 50/10", lines=6)
    rule_based_output = gr.Textbox(label="Baseline C: Rule-Based Adaptive", lines=6)
    adaptive_output = gr.Textbox(label="Personalized Adaptive Planner", lines=6)
    rationale_output = gr.Textbox(label="Rationale", lines=8)

    run_button.click(
        fn=run_all_planners,
        inputs=[user_id, task_type, time_of_day, energy, last_outcome],
        outputs=[
            fixed_25_output,
            fixed_50_output,
            rule_based_output,
            adaptive_output,
            rationale_output,
        ],
    )


if __name__ == "__main__":
    demo.launch()