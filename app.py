from __future__ import annotations

from typing import Any

import gradio as gr

from planner.block_generator import format_plan
from planner.planner_orchestrator import build_planner_bundle
from planner.replanning_agent import replan_after_feedback

PLANNER_OPTIONS = [
    ("Fixed 25/5", "fixed_25"),
    ("Fixed 50/10", "fixed_50"),
    ("Rule-Based Adaptive", "rule_based"),
    ("Hard-Coded Personalized", "hardcoded_personalized"),
    ("Generic LLM", "generic_llm"),
    ("Personalized LLM", "personalized_llm"),
]


PlannerBundle = dict[str, Any]
PlanBlock = dict[str, Any]


def safe_build_bundle(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
) -> tuple[str, ...]:
    try:
        bundle = build_planner_bundle(
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            last_outcome=last_outcome,
        )
    except Exception as error:
        message = f"Planner error: {error}"
        return (
            message,
            message,
            message,
            message,
            message,
            message,
            message,
            message,
            message,
            message,
            {},
        )

    evidence = bundle["evidence"]
    evidence_text = "Relevant memory\n" + "\n".join(
        f"- {item['text']} (score={item.get('score', 0)})"
        for item in evidence["memory_items"]
    )
    evidence_text += "\n\nRetrieved knowledge\n" + "\n".join(
        f"- {item['text']} (score={item.get('score', 0)})"
        for item in evidence["knowledge_items"]
    )

    return (
        format_plan(bundle["fixed_25"]["plan"]),
        format_plan(bundle["fixed_50"]["plan"]),
        format_plan(bundle["rule_based"]["plan"]),
        format_plan(bundle["hardcoded_personalized"]["plan"]),
        bundle["hardcoded_personalized"]["rationale"],
        format_plan(bundle["generic_llm"]["plan"]),
        bundle["generic_llm"]["rationale"],
        format_plan(bundle["personalized_llm"]["plan"]),
        bundle["personalized_llm"]["rationale"],
        evidence_text,
        bundle,
    )


def _plan_from_state(bundle: PlannerBundle, planner_key: str) -> list[PlanBlock]:
    planner = bundle.get(planner_key, {})
    return planner.get("plan", [])


def run_replan(
    bundle: PlannerBundle,
    planner_key: str,
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    feedback_outcome: str,
    actual_sustainable_focus: int,
    notes: str,
) -> tuple[str, str]:
    if not bundle:
        return "Generate an initial plan first.", ""

    current_plan = _plan_from_state(bundle, planner_key)
    if not current_plan:
        return "Selected planner has no available plan.", ""

    try:
        revised_plan, rationale = replan_after_feedback(
            planner_type=planner_key,
            current_plan=current_plan,
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            feedback_outcome=feedback_outcome,
            actual_sustainable_focus=actual_sustainable_focus,
            notes=notes,
        )
        return format_plan(revised_plan), rationale
    except Exception as error:
        message = f"Replanning error: {error}"
        return message, message


with gr.Blocks() as demo:
    gr.Markdown("# Adaptive Focus Planner")
    gr.Markdown(
        "Generate baseline and LLM-based plans, inspect retrieved evidence, "
        "and simulate replanning after feedback."
    )

    bundle_state = gr.State({})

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
        energy = gr.Slider(minimum=1, maximum=5, step=1, value=4, label="Energy Level")

    last_outcome = gr.Dropdown(
        choices=["completed", "interrupted", "extended", "abandoned"],
        value="completed",
        label="Last Session Outcome",
    )

    generate_button = gr.Button("Generate All Plans")

    with gr.Tab("Planner Comparison"):
        fixed_25_output = gr.Textbox(label="Baseline A: Fixed 25/5", lines=6)
        fixed_50_output = gr.Textbox(label="Baseline B: Fixed 50/10", lines=6)
        rule_based_output = gr.Textbox(label="Baseline C: Rule-Based Adaptive", lines=6)
        hardcoded_output = gr.Textbox(label="Hard-Coded Personalized Planner", lines=6)
        hardcoded_rationale = gr.Textbox(label="Hard-Coded Planner Rationale", lines=6)
        generic_output = gr.Textbox(label="Generic LLM Planner", lines=6)
        generic_rationale = gr.Textbox(label="Generic LLM Rationale", lines=6)
        personalized_output = gr.Textbox(label="Personalized LLM Planner", lines=6)
        personalized_rationale = gr.Textbox(label="Personalized LLM Rationale", lines=6)

    with gr.Tab("Retrieved Evidence"):
        evidence_output = gr.Textbox(label="Memory + Knowledge Evidence", lines=18)

    with gr.Tab("Replanning Agent"):
        planner_choice = gr.Dropdown(
            choices=PLANNER_OPTIONS,
            value="personalized_llm",
            label="Planner to Replan",
        )
        feedback_outcome = gr.Dropdown(
            choices=["completed", "interrupted", "extended", "abandoned"],
            value="completed",
            label="Outcome After First Block",
        )
        actual_sustainable_focus = gr.Slider(
            minimum=10,
            maximum=90,
            step=1,
            value=40,
            label="Actual Sustainable Focus",
        )
        notes = gr.Textbox(label="Notes", value="", lines=3)
        replan_button = gr.Button("Replan Remaining Blocks")
        replanned_output = gr.Textbox(label="Replanned Schedule", lines=8)
        replanned_rationale = gr.Textbox(label="Replanning Rationale", lines=6)

    generate_button.click(
        fn=safe_build_bundle,
        inputs=[user_id, task_type, time_of_day, energy, last_outcome],
        outputs=[
            fixed_25_output,
            fixed_50_output,
            rule_based_output,
            hardcoded_output,
            hardcoded_rationale,
            generic_output,
            generic_rationale,
            personalized_output,
            personalized_rationale,
            evidence_output,
            bundle_state,
        ],
    )

    replan_button.click(
        fn=run_replan,
        inputs=[
            bundle_state,
            planner_choice,
            user_id,
            task_type,
            time_of_day,
            energy,
            feedback_outcome,
            actual_sustainable_focus,
            notes,
        ],
        outputs=[replanned_output, replanned_rationale],
    )


if __name__ == "__main__":
    demo.launch()
