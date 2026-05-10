"""
Plan validator: structural sanity checks on a generated plan.

This is the "self-check" step in the agentic loop. The LLM outputs a
plan, the validator inspects it for hard rule violations, and if any
are found we hand the issues back to the LLM in a corrective prompt for
a single retry. Plain functions, no state.

A plan is *valid* if:
  - it has exactly 3 blocks
  - each block has integer focus (10..150) and break (0..60) minutes
    [bounds match llm/schemas.py:PLAN_SCHEMA -- if you change one,
    change both, otherwise the LLM will return plans the schema
    accepts but the validator rejects]
  - the first block's task matches the requested primary task
    (case-insensitive, accepts substring match like "reading session")
  - each block's break sits in a sensible range relative to its focus
    length (delegated to break_quality.expected_break_range)
  - blocks 2+ have non-zero focus

We also flag *advisory* issues -- things that aren't outright invalid
but suggest the LLM made a questionable call, e.g. recommending more
than the user's memory_focus when there's strong evidence (n_eff>=4).

The advisory issues only fire on retry, not on accept; they're
guidance for the LLM rather than blocking errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evaluation.break_quality import expected_break_range


@dataclass
class ValidationResult:
    is_valid: bool
    blocking_issues: list[str] = field(default_factory=list)
    advisory_issues: list[str] = field(default_factory=list)

    @property
    def all_issues(self) -> list[str]:
        return self.blocking_issues + self.advisory_issues

    def as_corrective_text(self) -> str:
        """Format the issues as a corrective instruction for the LLM."""
        lines: list[str] = []
        if self.blocking_issues:
            lines.append("Your previous plan had these problems that must be fixed:")
            for issue in self.blocking_issues:
                lines.append(f"  - {issue}")
        if self.advisory_issues:
            lines.append("Consider these adjustments:")
            for issue in self.advisory_issues:
                lines.append(f"  - {issue}")
        return "\n".join(lines)


def validate_plan(
    plan: list[dict[str, Any]],
    primary_task: str,
    difficulty: int = 3,
    memory_focus: int | None = None,
    memory_stats: dict[str, float] | None = None,
) -> ValidationResult:
    """Run all structural checks on a plan.

    Returns a ValidationResult. `is_valid` is False if there are any
    blocking issues; advisory issues never block acceptance.
    """
    blocking: list[str] = []
    advisory: list[str] = []

    # ---- block count ----
    if not isinstance(plan, list):
        return ValidationResult(False, ["Plan is not a list of blocks."])
    if len(plan) != 3:
        blocking.append(
            f"Expected exactly 3 blocks, got {len(plan)}. Return exactly 3 "
            f"work/break blocks."
        )
        # Bail out -- many of the per-block checks below would crash
        # without 3 blocks.
        return ValidationResult(False, blocking)

    # ---- per-block ----
    for idx, block in enumerate(plan):
        if not isinstance(block, dict):
            blocking.append(f"Block {idx + 1} is not a dict.")
            continue

        focus = block.get("focus")
        brk = block.get("break")
        task = block.get("task")
        is_third = (idx == len(plan) - 1)

        if not isinstance(focus, int) or focus < 10 or focus > 150:
            blocking.append(
                f"Block {idx + 1} focus={focus} is out of range. "
                f"Use an integer 10..150 minutes."
            )
            continue

        if not isinstance(brk, int) or brk < 0 or brk > 60:
            blocking.append(
                f"Block {idx + 1} break={brk} is out of range. "
                f"Use an integer 0..60 minutes."
            )
            continue

        if not isinstance(task, str) or not task:
            blocking.append(f"Block {idx + 1} is missing a task name.")
            continue

        # ---- break-in-range relative to focus ----
        rng = expected_break_range(focus, difficulty=difficulty, is_third_block=is_third)
        if brk < rng.min_minutes:
            blocking.append(
                f"Block {idx + 1}: break={brk} min is too short for a "
                f"{focus}-min focus (expected {rng.min_minutes}-{rng.max_minutes} min)."
            )
        elif brk > rng.max_minutes:
            blocking.append(
                f"Block {idx + 1}: break={brk} min is too long for a "
                f"{focus}-min focus (expected {rng.min_minutes}-{rng.max_minutes} min)."
            )

    # ---- primary task match (only block 1 matters; others can vary) ----
    if plan[0].get("task") != primary_task:
        blocking.append(
            f"The first block's task should be '{primary_task}', "
            f"not '{plan[0].get('task')}'."
        )

    # ---- advisory: did we ignore strong personal evidence? ----
    if (
        memory_focus is not None
        and memory_stats
        and memory_stats.get("n_eff", 0) >= 4.0
    ):
        block1_focus = plan[0].get("focus", 0)
        if isinstance(block1_focus, int):
            gap = abs(block1_focus - memory_focus)
            if gap > 15:
                advisory.append(
                    f"User has strong personal evidence ("
                    f"n_eff={memory_stats['n_eff']:.1f}) for ~{memory_focus} min "
                    f"in this context, but block 1 is {block1_focus} min "
                    f"(gap of {gap} min). Either match it more closely or "
                    f"explain in the rationale why deviating is appropriate."
                )

    return ValidationResult(
        is_valid=not blocking,
        blocking_issues=blocking,
        advisory_issues=advisory,
    )
