import gradio as gr

from config import HEURISTICS_PATH, MEMORY_PATH
from llm.generic_llm_planner import generate_generic_llm_plan
from llm.personalized_llm_planner import generate_personalized_llm_plan
from planner import adaptive_planner, fixed_long_focus, fixed_pomodoro, rule_based_planner
from planner.adaptive_planner import get_memory_focus, load_json, retrieve_heuristics
from planner.block_generator import format_plan


def safe_llm_call(fn, *args, **kwargs):
    try:
        plan, rationale = fn(*args, **kwargs)
        return format_plan(plan), rationale
    except Exception as e:
        return f"LLM planner error: {str(e)}", f"LLM planner error: {str(e)}"


def run_all_planners(
        user_id: str, 
        task_type: str, 
        time_of_day: str, 
        energy: int, 
        last_outcome: str
    ):
    plan_fixed_25 = fixed_pomodoro(task_type)
    plan_fixed_50 = fixed_long_focus(task_type)
    plan_rule_based = rule_based_planner(task_type, time_of_day, energy, last_outcome)

    plan_adaptive, adaptive_rationale = adaptive_planner(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
        memory_path=MEMORY_PATH,
        heuristics_path=HEURISTICS_PATH,
    )

    memory = load_json(MEMORY_PATH, {})
    heuristics = load_json(HEURISTICS_PATH, [])
    memory_focus = get_memory_focus(memory, user_id, task_type, time_of_day)
    matched_heuristics = retrieve_heuristics(heuristics, task_type, energy, time_of_day)

    generic_llm_output, generic_llm_rationale = safe_llm_call(
        generate_generic_llm_plan,
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
    )

    personalized_llm_output, personalized_llm_rationale = safe_llm_call(
        generate_personalized_llm_plan,
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
        memory_focus=memory_focus,
        retrieved_heuristics=matched_heuristics,
    )

    return (
        format_plan(plan_fixed_25),
        format_plan(plan_fixed_50),
        format_plan(plan_rule_based),
        format_plan(plan_adaptive),
        adaptive_rationale,
        generic_llm_output,
        generic_llm_rationale,
        personalized_llm_output,
        personalized_llm_rationale,
    )


with gr.Blocks() as demo:
    gr.Markdown("# Adaptive Focus Planner")
    gr.Markdown(
        "Compare fixed baselines, rule-based planning, hard-coded personalized planning, "
        "a generic LLM baseline, and a personalized LLM planner."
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

    adaptive_output = gr.Textbox(label="Hard-Coded Personalized Planner", lines=6)
    adaptive_rationale_output = gr.Textbox(label="Hard-Coded Planner Rationale", lines=6)

    generic_llm_output = gr.Textbox(label="Baseline D: Generic LLM Planner", lines=6)
    generic_llm_rationale_output = gr.Textbox(label="Generic LLM Rationale", lines=6)

    personalized_llm_output = gr.Textbox(label="Personalized LLM Planner", lines=6)
    personalized_llm_rationale_output = gr.Textbox(label="Personalized LLM Rationale", lines=6)

    run_button.click(
        fn=run_all_planners,
        inputs=[user_id, task_type, time_of_day, energy, last_outcome],
        outputs=[
            fixed_25_output,
            fixed_50_output,
            rule_based_output,
            adaptive_output,
            adaptive_rationale_output,
            generic_llm_output,
            generic_llm_rationale_output,
            personalized_llm_output,
            personalized_llm_rationale_output,
        ],
    )


if __name__ == "__main__":
    demo.launch()