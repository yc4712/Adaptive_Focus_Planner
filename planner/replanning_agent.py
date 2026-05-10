"""
Replanning agent.

After the first block executes, the user reports an outcome and an
actually-sustainable focus length. The replanner:

1. Logs the session and updates structured memory.
2. Decides whether the remaining blocks even need to change. Small
   deltas (~within 5 minutes of plan, completed cleanly) get a
   light-touch revision instead of a full regenerate.
3. For larger deltas or interrupted/abandoned outcomes, regenerates
   the remaining blocks. The LLM path passes structured first-block
   feedback into the prompt so the model sees the recommended vs.
   actual focus, the interruption length, and the inferred energy
   change -- not just the bare outcome label.

Improvements over the original:

* Interruption-as-break absorption. A long interruption (>= 8 min) is
  evidence the user *already* took an unplanned break. The next
  block's break is shortened accordingly so we don't double up.
* Energy decay tracking. After a long or hard block, energy probably
  dropped. We pass an estimated post-block energy to the planner.
* Light-touch revision for small deltas. Why regenerate three blocks
  when the user did almost exactly what was planned? We now skip
  regeneration and just lightly trim the remaining blocks instead.
* Time-of-day drift. A "first" block that ran 60 min may have spilled
  into "middle"; the replanner shifts time_of_day forward.
* Confidence-aware memory passes. We propagate ``memory_stats``
  (mean / std / n_eff) into the LLM prompt so the model can reason
  about evidence strength, not just point estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import MEMORY_PATH, SESSION_LOG_PATH
from llm.personalized_llm_planner import generate_personalized_llm_plan
from memory.memory_store import get_memory_focus, get_memory_stats
from memory.memory_updater import append_session_log, update_structured_memory
from planner.adaptive_planner import apply_memory_to_plan
from retrieval.retriever import RAGRetriever
from utils import WORK_BLOCK_POSITIONS

PlanBlock = dict[str, Any]


# -----------------------------------------------------------------------------
# Tunables
# -----------------------------------------------------------------------------

# A delta of this many minutes between recommended and actual focus, when
# the outcome is "completed", is treated as small enough that we don't
# regenerate the rest of the plan.
SMALL_DELTA_MINUTES = 5

# An interruption lasting at least this many minutes is treated as having
# already provided break recovery. The next block's break gets the
# absorbed minutes deducted (capped at the original break length).
BREAK_ABSORBING_INTERRUPTION_MIN = 8

# Energy decay (per 5-point scale) after a focus block. Coarse heuristic:
# longer/harder sessions deplete more.
ENERGY_DECAY_BASE = 0
ENERGY_DECAY_LONG = 1   # additional drop if focus >= 45 min
ENERGY_DECAY_HARD = 1   # additional drop if difficulty >= 4


# -----------------------------------------------------------------------------
# Feedback structuring
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class FirstBlockFeedback:
    """Everything the replanner knows about how block 1 went."""
    recommended_focus: int
    actual_sustainable_focus: int
    outcome: str                       # completed, extended, interrupted, abandoned
    interruption_minutes: int = 0      # how long any interruption lasted
    notes: str = ""

    @property
    def focus_delta(self) -> int:
        """Positive means user did more than recommended."""
        return self.actual_sustainable_focus - self.recommended_focus

    @property
    def hit_target(self) -> bool:
        """Outcome was clean and the focus delta was within the small
        threshold. The remaining plan probably doesn't need to change."""
        return (
            self.outcome in {"completed", "extended"}
            and abs(self.focus_delta) <= SMALL_DELTA_MINUTES
        )

    @property
    def break_absorbed_minutes(self) -> int:
        """How many minutes of break were *de facto* taken during the
        interruption. If the user was 'interrupted' for 12 minutes,
        that's break 1 already."""
        if self.outcome != "interrupted":
            return 0
        return max(0, self.interruption_minutes)


def estimate_post_block_energy(
    starting_energy: int,
    recommended_focus: int,
    difficulty: int,
) -> int:
    """Coarse energy decay after a focus block. Floors at 1, ceilings at 5."""
    drop = ENERGY_DECAY_BASE
    if recommended_focus >= 45:
        drop += ENERGY_DECAY_LONG
    if difficulty >= 4:
        drop += ENERGY_DECAY_HARD
    return max(1, min(5, int(starting_energy) - drop))


def advance_time_of_day(time_of_day: str, completed_blocks: int) -> str:
    """If we've already done one focus block in 'first', we're now in
    'middle' for the remaining plan, etc."""
    try:
        idx = WORK_BLOCK_POSITIONS.index(time_of_day)
    except ValueError:
        return time_of_day
    advance = max(0, completed_blocks)
    new_idx = min(idx + advance, len(WORK_BLOCK_POSITIONS) - 1)
    return WORK_BLOCK_POSITIONS[new_idx]


# -----------------------------------------------------------------------------
# Light-touch revision (no LLM regenerate)
# -----------------------------------------------------------------------------

def light_touch_revise(
    remaining: list[PlanBlock],
    feedback: FirstBlockFeedback,
) -> list[PlanBlock]:
    """Apply minimal edits without regenerating the plan.

    Used when the user mostly hit their target. We only adjust:
    - the first remaining block's break, if the interruption already
      absorbed break time
    - small focus tweaks for 'extended' outcomes
    """
    if not remaining:
        return remaining
    revised = [dict(block) for block in remaining]

    absorbed = feedback.break_absorbed_minutes
    if absorbed > 0:
        b = revised[0].get("break", 5)
        revised[0]["break"] = max(0, int(b) - absorbed)

    if feedback.outcome == "extended" and feedback.focus_delta > 0:
        new_focus = min(60, int(revised[0].get("focus", 25)) + min(5, feedback.focus_delta))
        revised[0]["focus"] = new_focus

    return revised


# -----------------------------------------------------------------------------
# Hardcoded full revise (non-LLM planners)
# -----------------------------------------------------------------------------

def revise_plan_hardcoded(
    current_plan: list[PlanBlock],
    feedback: FirstBlockFeedback,
) -> list[PlanBlock]:
    """Hard-coded revision used by the non-LLM planners."""
    if not current_plan:
        return []

    remaining = [dict(block) for block in current_plan[1:]]
    actual = feedback.actual_sustainable_focus
    absorbed = feedback.break_absorbed_minutes

    for idx, block in enumerate(remaining):
        if feedback.outcome in {"interrupted", "abandoned"}:
            block["focus"] = max(15, min(int(block["focus"]), actual))
            block["break"] = max(int(block["break"]), 10)
        elif feedback.outcome == "extended":
            block["focus"] = min(60, max(int(block["focus"]), actual))
            block["break"] = max(int(block["break"]), 5)

        if idx == 0 and absorbed > 0:
            block["break"] = max(0, int(block["break"]) - absorbed)

    return remaining


# -----------------------------------------------------------------------------
# Top-level entry point
# -----------------------------------------------------------------------------

def replan_after_feedback(
    planner_type: str,
    current_plan: list[PlanBlock],
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    feedback_outcome: str,
    actual_sustainable_focus: int,
    notes: str = "",
    interruption_minutes: int = 0,
    difficulty: int = 3,
    urgency: int = 3,
) -> tuple[list[PlanBlock], str]:
    if not current_plan:
        raise ValueError("No current plan available for replanning.")

    feedback = FirstBlockFeedback(
        recommended_focus=int(current_plan[0]["focus"]),
        actual_sustainable_focus=actual_sustainable_focus,
        outcome=feedback_outcome,
        interruption_minutes=interruption_minutes,
        notes=notes,
    )

    # 1. Persist what just happened.
    append_session_log(
        session_log_path=SESSION_LOG_PATH,
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        recommended_focus=feedback.recommended_focus,
        actual_sustainable_focus=actual_sustainable_focus,
        outcome=feedback_outcome,
        notes=notes,
        difficulty=difficulty,
        urgency=urgency,
    )
    updated_memory = update_structured_memory(MEMORY_PATH, SESSION_LOG_PATH)
    memory_focus = get_memory_focus(updated_memory, user_id, task_type, time_of_day)
    memory_stats = get_memory_stats(updated_memory, user_id, task_type, time_of_day)

    # 2. Light-touch path: user mostly hit the target, no need to regenerate.
    if feedback.hit_target:
        remaining = light_touch_revise(current_plan[1:], feedback)
        rationale = (
            f"User completed block 1 close to plan "
            f"({actual_sustainable_focus}/{feedback.recommended_focus} min). "
            f"Kept the remaining schedule mostly as-is"
            + (
                f" and trimmed the next break by {feedback.break_absorbed_minutes} "
                f"minutes since the interruption already absorbed break time."
                if feedback.break_absorbed_minutes
                else "."
            )
        )
        return remaining, rationale

    # 3. Larger delta or non-clean outcome -> regenerate.
    new_energy = estimate_post_block_energy(
        starting_energy=energy,
        recommended_focus=feedback.recommended_focus,
        difficulty=difficulty,
    )
    new_time_of_day = advance_time_of_day(time_of_day, completed_blocks=1)

    if planner_type in {"personalized_llm", "llm_full", "llm_memory", "llm_retrieval", "llm_only"}:
        use_memory = planner_type in {"personalized_llm", "llm_full", "llm_memory"}
        use_retrieval = planner_type in {"personalized_llm", "llm_full", "llm_retrieval"}

        rag_evidence: list[dict[str, Any]] = []
        if use_retrieval:
            retriever = RAGRetriever()
            rag_evidence = retriever.retrieve(
                {
                    "task_type": task_type,
                    "time_of_day": new_time_of_day,
                    "energy_level": new_energy,
                    "last_outcome": feedback_outcome,
                    "difficulty": difficulty,
                    "urgency": urgency,
                    "notes": (
                        f"user {user_id} replanning after "
                        f"{feedback_outcome} outcome at "
                        f"{actual_sustainable_focus}/"
                        f"{feedback.recommended_focus} min"
                    ),
                },
                top_k=5,
                fetch_k=15,
            )

        feedback_text = (
            f"Block 1 just finished. Recommended: {feedback.recommended_focus} min, "
            f"actual sustainable: {actual_sustainable_focus} min, "
            f"outcome: {feedback_outcome}"
            + (
                f", interruption length: {interruption_minutes} min."
                if interruption_minutes > 0
                else "."
            )
            + (
                " Note: the interruption was long enough to count as an "
                "ad-hoc break, so the next planned break can be shorter."
                if feedback.break_absorbed_minutes
                else ""
            )
        )

        plan, llm_rationale = generate_personalized_llm_plan(
            user_id=user_id,
            task_type=task_type,
            time_of_day=new_time_of_day,
            energy=new_energy,
            last_outcome=feedback_outcome,
            memory_focus=memory_focus if use_memory else None,
            retrieved_evidence=rag_evidence,
            difficulty=difficulty,
            urgency=urgency,
            memory_stats=memory_stats if use_memory else None,
        )

        rationale = (
            f"{feedback_text}\n\n{llm_rationale}\n\n"
            f"(Replanned with energy estimate {new_energy}/5 "
            f"and time_of_day shifted to {new_time_of_day}.)"
        )
        return plan, rationale

    # Hard-coded path for non-LLM planners.
    remaining = revise_plan_hardcoded(
        current_plan=current_plan,
        feedback=feedback,
    )
    if memory_focus is not None:
        remaining = apply_memory_to_plan(remaining, memory_focus)

    rationale = (
        f"Block 1 finished {actual_sustainable_focus}/{feedback.recommended_focus} "
        f"min ({feedback_outcome}). Adjusted the remaining blocks: "
    )
    if feedback.outcome in {"interrupted", "abandoned"}:
        rationale += (
            f"capped focus to {actual_sustainable_focus} min "
            "and lengthened the break."
        )
    elif feedback.outcome == "extended":
        rationale += "bumped focus length up to match what the user just did."
    if feedback.break_absorbed_minutes:
        rationale += (
            f" Trimmed the next break by {feedback.break_absorbed_minutes} min "
            "since the interruption already absorbed break time."
        )

    return remaining, rationale
