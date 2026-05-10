from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import gradio as gr

from config import MEMORY_PATH, SESSION_LOG_PATH
from memory.memory_updater import append_session_log, update_structured_memory
from planner.block_generator import format_plan
from planner.planner_orchestrator import build_planner_bundle
from planner.replanning_agent import replan_after_feedback
from utils import TASK_TYPES, WORK_BLOCK_POSITIONS


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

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

PLANNER_CHOICES = [(label, key) for key, label, _ in OUTPUT_LAYOUT]


PlannerBundle = dict[str, Any]


# ---------------------------------------------------------------------------
# Demo presets — one-click prefill for the live demo
# ---------------------------------------------------------------------------
#
# Each preset prefills user_id + task + time_of_day + energy + difficulty +
# urgency + last_outcome in a single click, so the demo doesn't waste time
# adjusting six sliders for every scenario.
#
# u05 was chosen as the demo subject because they have 11 non-outlier
# real sessions across 5 distinct (task, time) cells, so the memory panel
# has interesting structure regardless of which preset we pick.
#
# (label, dict-of-control-values)

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "(no preset)": {},
    "u05 — reading at night, normal": {
        "user_id": "u05",
        "task_type": "reading",
        "time_of_day": "night",
        "energy": 4,
        "difficulty": 3,
        "urgency": 2,
        "last_outcome": "completed",
    },
    "u05 — coding morning, last interrupted": {
        "user_id": "u05",
        "task_type": "coding",
        "time_of_day": "first",
        "energy": 3,
        "difficulty": 4,
        "urgency": 4,
        "last_outcome": "interrupted",
    },
    "u05 — writing late, low energy": {
        "user_id": "u05",
        "task_type": "writing",
        "time_of_day": "late",
        "energy": 2,
        "difficulty": 3,
        "urgency": 3,
        "last_outcome": "completed",
    },
    "u03 — coding morning, high urgency": {
        "user_id": "u03",
        "task_type": "coding",
        "time_of_day": "first",
        "energy": 4,
        "difficulty": 3,
        "urgency": 5,
        "last_outcome": "completed",
    },
    "new_user — coding morning (no memory)": {
        "user_id": "new_user",
        "task_type": "coding",
        "time_of_day": "first",
        "energy": 4,
        "difficulty": 3,
        "urgency": 3,
        "last_outcome": "completed",
    },
}


def known_user_ids() -> list[str]:
    """User dropdown choices = real users from sample_user.json + new_user.

    Falls back to the canonical synthetic users if the sample file is
    missing (e.g. fresh checkout, before scripts/seed_demo_memory.py).
    """
    fallback = ["u1", "u2", "new_user"]
    try:
        with Path("data/sample_user.json").open("r", encoding="utf-8") as f:
            memory = json.load(f)
        users = sorted(memory.keys())
        if users:
            return users + ["new_user"]
        return fallback
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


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
# Memory snapshot/restore for repeatable demos
# ---------------------------------------------------------------------------
#
# The live demo logs sessions and replans, both of which mutate
# data/sample_user.json + data/user_sessions.json. To replay the same demo
# multiple times, we snapshot the state on app startup and expose a
# "Reset to demo state" button.

DEMO_SNAPSHOT_DIR = Path("data/_demo_snapshot")
SNAPSHOT_FILES = (
    Path("data/sample_user.json"),
    Path("data/user_sessions.json"),
)


def _take_snapshot() -> None:
    DEMO_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for src in SNAPSHOT_FILES:
        if src.exists():
            shutil.copy(src, DEMO_SNAPSHOT_DIR / src.name)


def _restore_snapshot() -> str:
    if not DEMO_SNAPSHOT_DIR.exists():
        return "No snapshot found. Restart the app to take one."
    restored = []
    for src in SNAPSHOT_FILES:
        snap = DEMO_SNAPSHOT_DIR / src.name
        if snap.exists():
            shutil.copy(snap, src)
            restored.append(src.name)
    return f"Restored: {', '.join(restored)}" if restored else "Nothing to restore."


# Snapshot current state at import time so /reset works without ceremony.
_take_snapshot()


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
    interruption_minutes: int,
    notes: str,
    difficulty: int = 3,
    urgency: int = 3,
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
            interruption_minutes=interruption_minutes,
            difficulty=difficulty,
            urgency=urgency,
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
    Manually log a completed session and update structured memory. Same
    learning step that runs inside replan_after_feedback, exposed as a
    standalone action so users can demo the learning loop without needing
    to also generate a replan.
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


def apply_preset(preset_name: str):
    """Return Gradio component updates for the inputs corresponding to
    a demo preset. Order: user_id, task_type, time_of_day, energy,
    difficulty, urgency, last_outcome."""
    config = DEMO_PRESETS.get(preset_name, {})
    if not config:
        return tuple(gr.update() for _ in range(7))
    return (
        gr.update(value=config["user_id"]),
        gr.update(value=config["task_type"]),
        gr.update(value=config["time_of_day"]),
        gr.update(value=config["energy"]),
        gr.update(value=config["difficulty"]),
        gr.update(value=config["urgency"]),
        gr.update(value=config["last_outcome"]),
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Adaptive Focus Planner") as demo:
    gr.Markdown("# Adaptive Focus Planner")
    gr.Markdown(
        "Generate baseline and LLM-based plans, run an ablation across LLM "
        "variants (no memory/no retrieval -> full), inspect retrieved "
        "evidence, log completed sessions to update memory, and replan "
        "after feedback."
    )

    bundle_state = gr.State({})

    with gr.Row():
        demo_preset = gr.Dropdown(
            choices=list(DEMO_PRESETS.keys()),
            value="(no preset)",
            label="Demo Preset",
            scale=3,
        )
        reset_button = gr.Button("Reset memory to startup snapshot", scale=1)
    reset_status = gr.Textbox(label="", visible=True, lines=1, value="")

    with gr.Row():
        user_id = gr.Dropdown(
            choices=known_user_ids(), value=known_user_ids()[0], label="User ID",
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

    generate_button = gr.Button("Generate All Plans", variant="primary")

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
        gr.Markdown(
            "Replan blocks 2 and 3 after observing the outcome of block 1. "
            "When an interruption is long enough (>= 8 min), the agent "
            "treats it as an ad-hoc break and trims the next planned break."
        )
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
            label="Actual Sustainable Focus (minutes)",
        )
        interruption_minutes = gr.Slider(
            minimum=0, maximum=60, step=1, value=0,
            label="Interruption Length (minutes; 0 if not interrupted)",
        )
        replan_notes = gr.Textbox(label="Notes", value="", lines=2)
        replan_button = gr.Button("Replan Remaining Blocks", variant="primary")
        replanned_output = gr.Textbox(label="Replanned Schedule", lines=8)
        replanned_rationale = gr.Textbox(label="Replanning Rationale", lines=8)

    # ---- wire everything ---------------------------------------------------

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
            energy, feedback_outcome, actual_sustainable_focus,
            interruption_minutes, replan_notes,
            difficulty, urgency,
        ],
        outputs=[replanned_output, replanned_rationale],
    )

    demo_preset.change(
        fn=apply_preset,
        inputs=[demo_preset],
        outputs=[user_id, task_type, time_of_day, energy, difficulty, urgency, last_outcome],
    )

    reset_button.click(
        fn=lambda: _restore_snapshot(),
        inputs=[],
        outputs=[reset_status],
    )


if __name__ == "__main__":
    demo.launch()
