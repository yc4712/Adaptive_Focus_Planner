from __future__ import annotations

from typing import Any

import gradio as gr

from config import MEMORY_PATH, SESSION_LOG_PATH
from memory.memory_updater import append_session_log, update_structured_memory
from planner.block_generator import format_plan
from planner.planner_orchestrator import build_planner_bundle
from planner.replanning_agent import replan_after_feedback
from utils import TASK_TYPES, WORK_BLOCK_POSITIONS


# ---------------------------------------------------------------------------
# Layout description
# ---------------------------------------------------------------------------

# Order drives both the success-path output tuple and the error placeholders.
# Each entry: (planner_key, label, also_show_rationale).
OUTPUT_LAYOUT: tuple[tuple[str, str, bool], ...] = (
    ("fixed_25",                "Baseline A: Fixed 25/5",                   False),
    ("fixed_50",                "Baseline B: Fixed 50/10",                  False),
    ("rule_based",              "Baseline C: Rule-Based Adaptive",          False),
    ("hardcoded_personalized",  "Hard-Coded Personalized Planner",          True),
    ("llm_only",                "Ablation 1: LLM Only",                     True),
    ("llm_memory",              "Ablation 2: LLM + Memory",                 True),
    ("llm_retrieval",           "Ablation 3: LLM + Retrieval",              True),
    ("llm_full",                "Ablation 4: LLM + Memory + Retrieval",     True),
)

# Choices for the replanning dropdown (one per planner shown above).
PLANNER_CHOICES = [(label, key) for key, label, _ in OUTPUT_LAYOUT]


PlannerBundle = dict[str, Any]


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _flatten_bundle_outputs(bundle: PlannerBundle, evidence_text: str) -> tuple:
    outputs: list[Any] = []
    for key, _, show_rationale in OUTPUT_LAYOUT:
        planner = bundle.get(key, {})
        outputs.append(format_plan(planner.get("plan", [])))
        if show_rationale:
            outputs.append(planner.get("rationale", ""))
    outputs.append(evidence_text)
    outputs.append(bundle)
    return tuple(outputs)


def _error_outputs(message: str) -> tuple:
    outputs: list[Any] = []
    for _, _, show_rationale in OUTPUT_LAYOUT:
        outputs.append(message)
        if show_rationale:
            outputs.append(message)
    outputs.append(message)
    outputs.append({})
    return tuple(outputs)


def _format_evidence(evidence: dict[str, Any]) -> str:
    memory_lines = "\n".join(
        f"- {item['text']} (score={item.get('score', 0)})"
        for item in evidence.get("memory_items", [])
    ) or "- None"

    # Display the full chunk text. The chunker now produces sentence-aligned
    # chunks so they read cleanly start to finish; truncating to 500 chars
    # used to cut them mid-sentence, which made the panel look like the
    # planner was getting partial evidence (it isn't -- the planner always
    # received the full text via bundle_state).
    rag_lines = "\n".join(
        f"- chunk_id={item.get('chunk_id')} | "
        f"score={round(float(item.get('score', 0.0)), 4)}\n"
        f"  title={item.get('title', '')}\n"
        f"  text={item.get('text', '')}"
        for item in evidence.get("rag_evidence", [])
    ) or "- None"

    return (
        "Relevant memory\n"
        f"{memory_lines}\n\n"
        "RAG query\n"
        f"{evidence.get('rag_query', 'None')}\n\n"
        "Retrieved RAG evidence\n"
        f"{rag_lines}"
    )


# ---------------------------------------------------------------------------
# Button handlers
# ---------------------------------------------------------------------------

def safe_build_bundle(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    difficulty: int,
    urgency: int,
) -> tuple:
    try:
        bundle = build_planner_bundle(
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            last_outcome=last_outcome,
            difficulty=difficulty,
            urgency=urgency,
        )
    except Exception as error:
        return _error_outputs(f"Planner error: {error}")

    evidence_text = _format_evidence(bundle.get("evidence", {}))
    return _flatten_bundle_outputs(bundle, evidence_text)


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

    current_plan = bundle.get(planner_key, {}).get("plan", [])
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
    except Exception as error:
        message = f"Replanning error: {error}"
        return message, message

    return format_plan(revised_plan), rationale


def run_log_session(
    user_id: str,
    task_type: str,
    time_of_day: str,
    recommended_focus: int,
    actual_sustainable_focus: int,
    outcome: str,
    notes: str,
    difficulty: int = 3,
    urgency: int = 3,
) -> str:
    """
    Manually log a completed session and update structured memory. This is
    the same learning step that runs inside replan_after_feedback, exposed
    as a standalone action so users can demo the learning loop without
    needing to also generate a replan.
    """
    try:
        record = append_session_log(
            session_log_path=SESSION_LOG_PATH,
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            recommended_focus=recommended_focus,
            actual_sustainable_focus=actual_sustainable_focus,
            outcome=outcome,
            notes=notes,
            difficulty=difficulty,
            urgency=urgency,
        )
        memory = update_structured_memory(MEMORY_PATH, SESSION_LOG_PATH)
        user_summary = memory.get(user_id, {})
    except Exception as error:
        return f"Failed to log session: {error}"

    # Memory now contains both bare keys (int recommendations) and _stats
    # subkeys (dicts with mean/std/n_eff). Display only the bare keys in the
    # summary; the stats are visible in the orchestrator's evidence panel.
    focus_lines = [
        f"  focus  {k}: {v} min (mean={memory[user_id].get(k + '_stats', {}).get('mean', '?')})"
        for k, v in sorted(user_summary.items())
        if not k.endswith("_stats") and not k.endswith("_break")
    ]
    break_lines = [
        f"  break  {k[:-6]}: {v} min (mean={memory[user_id].get(k + '_stats', {}).get('mean', '?')})"
        for k, v in sorted(user_summary.items())
        if k.endswith("_break")
    ]
    summary_lines = focus_lines + break_lines
    return (
        f"Session logged: {record}\n\n"
        f"Updated memory for {user_id}:\n"
        + ("\n".join(summary_lines) if summary_lines else "  (no entries yet)")
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks() as demo:
    gr.Markdown("# Adaptive Focus Planner")
    gr.Markdown(
        "Generate baseline and LLM-based plans, run an ablation across LLM "
        "variants (no memory/no retrieval -> full), inspect retrieved "
        "evidence, log completed sessions to update memory, and replan "
        "after feedback."
    )

    bundle_state = gr.State({})

    with gr.Row():
        user_id = gr.Dropdown(
            choices=["u1", "u2", "new_user"], value="u1", label="User ID",
        )
        task_type = gr.Dropdown(
            choices=list(TASK_TYPES),
            value=TASK_TYPES[0], label="Task Type",
        )

    with gr.Row():
        time_of_day = gr.Dropdown(
            choices=list(WORK_BLOCK_POSITIONS),
            value=WORK_BLOCK_POSITIONS[0], label="Work Block Position",
        )
        energy = gr.Slider(
            minimum=1, maximum=5, step=1, value=4, label="Energy Level",
        )

    last_outcome = gr.Dropdown(
        choices=["completed", "interrupted", "extended", "abandoned"],
        value="completed", label="Last Session Outcome",
    )

    with gr.Row():
        difficulty = gr.Slider(
            minimum=1, maximum=5, step=1, value=3,
            label="Task Difficulty (1=very easy, 5=very difficult)",
        )
        urgency = gr.Slider(
            minimum=1, maximum=5, step=1, value=3,
            label="Urgency / Deadline Pressure (1=none, 5=imminent)",
        )

    generate_button = gr.Button("Generate All Plans")

    # Build the output components dynamically so they line up with OUTPUT_LAYOUT.
    plan_outputs: list[gr.Textbox] = []
    rationale_outputs: dict[str, gr.Textbox] = {}
    with gr.Tab("Planner Comparison"):
        for key, label, show_rationale in OUTPUT_LAYOUT:
            plan_box = gr.Textbox(label=label, lines=6)
            plan_outputs.append(plan_box)
            if show_rationale:
                rationale_box = gr.Textbox(label=f"{label} — Rationale", lines=6)
                rationale_outputs[key] = rationale_box

    with gr.Tab("Retrieved Evidence"):
        evidence_output = gr.Textbox(
            label="Memory + Knowledge Evidence", lines=18
        )

    with gr.Tab("Log Session (manual learning)"):
        gr.Markdown(
            "Log a completed session to update structured memory. The same "
            "update runs automatically when you use the Replanning Agent tab."
        )
        log_recommended = gr.Slider(
            minimum=10, maximum=90, step=1, value=25,
            label="Recommended Focus (the planner suggested)",
        )
        log_actual = gr.Slider(
            minimum=10, maximum=90, step=1, value=40,
            label="Actual Sustainable Focus (what you did)",
        )
        log_outcome = gr.Dropdown(
            choices=["completed", "interrupted", "extended", "abandoned"],
            value="completed", label="Outcome",
        )
        log_notes = gr.Textbox(label="Notes", value="", lines=2)
        log_button = gr.Button("Log Session and Update Memory")
        log_output = gr.Textbox(label="Log result", lines=10)

    with gr.Tab("Replanning Agent"):
        planner_choice = gr.Dropdown(
            choices=PLANNER_CHOICES, value="llm_full",
            label="Planner to Replan",
        )
        feedback_outcome = gr.Dropdown(
            choices=["completed", "interrupted", "extended", "abandoned"],
            value="completed", label="Outcome After First Block",
        )
        actual_sustainable_focus = gr.Slider(
            minimum=10, maximum=90, step=1, value=40,
            label="Actual Sustainable Focus",
        )
        notes = gr.Textbox(label="Notes", value="", lines=3)
        replan_button = gr.Button("Replan Remaining Blocks")
        replanned_output = gr.Textbox(label="Replanned Schedule", lines=8)
        replanned_rationale = gr.Textbox(label="Replanning Rationale", lines=6)

    # Wire up generate button. Output order MUST match _flatten_bundle_outputs.
    generate_outputs: list[Any] = []
    for plan_box, (key, _, show_rationale) in zip(plan_outputs, OUTPUT_LAYOUT):
        generate_outputs.append(plan_box)
        if show_rationale:
            generate_outputs.append(rationale_outputs[key])
    generate_outputs.extend([evidence_output, bundle_state])

    generate_button.click(
        fn=safe_build_bundle,
        inputs=[user_id, task_type, time_of_day, energy, last_outcome, difficulty, urgency],
        outputs=generate_outputs,
    )

    log_button.click(
        fn=run_log_session,
        inputs=[
            user_id, task_type, time_of_day,
            log_recommended, log_actual, log_outcome, log_notes,
            difficulty, urgency,
        ],
        outputs=[log_output],
    )

    replan_button.click(
        fn=run_replan,
        inputs=[
            bundle_state, planner_choice, user_id, task_type, time_of_day,
            energy, feedback_outcome, actual_sustainable_focus, notes,
        ],
        outputs=[replanned_output, replanned_rationale],
    )


if __name__ == "__main__":
    demo.launch()
