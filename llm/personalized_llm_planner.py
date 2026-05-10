from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from config import HEURISTICS_PATH, MEMORY_PATH
from planner.adaptive_planner import adaptive_planner
from retrieval.retriever import RAGRetriever

from .client import get_openai_client
from .schemas import PLAN_SCHEMA, validate_plan_response


def build_system_prompt() -> str:
    return (
        "You are an adaptive personalized focus-planning assistant. "
        "Create exactly 3 realistic work/break blocks for short-horizon planning. "
        "You must use retrieved evidence when it is provided. "
        "Ground your decisions in the evidence and cite chunk_ids in used_evidence. "
        "Write the rationale in plain readable English. "
        "Do not copy citation strings, DOI text, reference lists, bracketed database tags, "
        "or special symbols from the evidence. "
        "Summarize the evidence in your own words."
    )


def build_memory_summary(
    user_id: str,
    task_type: str,
    time_of_day: str,
    memory_focus: Optional[int],
    memory_stats: Optional[Dict[str, float]] = None,
) -> str:
    if memory_focus is None:
        return "No matching personal memory found."

    base = (
        f"User {user_id} has a stored preference indicating that "
        f"{task_type} during {time_of_day} often works well with about "
        f"{memory_focus} minutes of focus time."
    )
    if not memory_stats:
        return base
 
    n_eff = float(memory_stats.get("n_eff", 0.0))
    mean = memory_stats.get("mean")
    std = memory_stats.get("std")

    # Translate n_eff into a confidence label the model can act on. The
    # cutoffs match the _memory_blend_weight ramp in adaptive_planner so
    # the LLM and the hard-coded planner agree on what 'strong evidence'
    # means.
    if n_eff < 1.0:
        confidence = "very low"
        guidance = (
            "Treat the recommendation as a weak prior; defer to retrieved "
            "evidence and the user's current context."
        )
    elif n_eff < 2.0:
        confidence = "low"
        guidance = (
            "The number is informative but noisy; bias only modestly toward "
            "the stored value."
        )
    elif n_eff < 4.0:
        confidence = "moderate"
        guidance = "You can rely on the stored value, but stay flexible."
    else:
        confidence = "high"
        guidance = (
            "Strong personal evidence; only deviate from the stored value if "
            "the current context is very different from past sessions."
        )
 
    detail = f" Underlying stats: mean={mean} min, std={std} min, n_eff={n_eff:.1f}."
    confidence_line = (
        f" Evidence strength: {confidence} (n_eff={n_eff:.1f}). {guidance}"
    )
    return base + detail + confidence_line


def build_evidence_section(retrieved_evidence: List[Dict[str, Any]]) -> str:
    if not retrieved_evidence:
        return "- None"

    # Pass the full chunk text to the LLM. The chunker now produces
    # sentence-aligned chunks (~1500-2200 chars typical) and slicing them
    # to 900 chars used to cut them mid-sentence -- the LLM was reasoning
    # over half-sentences. Keep the natural chunk boundaries.
    lines: list[str] = []
    for item in retrieved_evidence:
        lines.append(
            f"- chunk_id: {item['chunk_id']}\n"
            f"  title: {item.get('title', '')}\n"
            f"  score: {round(float(item.get('score', 0.0)), 4)}\n"
            f"  text: {item.get('text', '')}"
        )
    return "\n".join(lines)


def build_break_summary(
    memory_break: Optional[int],
    memory_break_stats: Optional[Dict[str, float]],
) -> str:
    if memory_break is None:
        return "No within-day break evidence yet -- pick a sensible default (5-10 min)."
    if not memory_break_stats:
        return f"Past within-day breaks averaged ~{memory_break} min before a successful next block."
    n_eff = float(memory_break_stats.get("n_eff", 0.0))
    mean = memory_break_stats.get("mean")
    std = memory_break_stats.get("std")
    return (
        f"Past within-day breaks for this user averaged {mean} min "
        f"(std={std}, n_eff={n_eff:.1f}) before a successfully completed next block. "
        f"A safe break length is around {memory_break} min. Recommending "
        "noticeably less risks the next block being interrupted."
    )


def build_user_prompt(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_focus: Optional[int],
    retrieved_evidence: List[Dict[str, Any]],
    difficulty: int = 3,
    urgency: int = 3,
    memory_stats: Optional[Dict[str, float]] = None,
    memory_break: Optional[int] = None,
    memory_break_stats: Optional[Dict[str, float]] = None,
) -> str:
    memory_summary = build_memory_summary(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        memory_focus=memory_focus,
        memory_stats=memory_stats,
    )
    break_summary = build_break_summary(memory_break, memory_break_stats)
    evidence_text = build_evidence_section(retrieved_evidence)

    return f"""
Create the next 3 focus/break blocks for this user.

User context:
- user_id: {user_id}
- primary task: {task_type}
- time_of_day: {time_of_day}
- energy: {energy}/5
- task difficulty: {difficulty}/5
- urgency: {urgency}/5
- last_outcome: {last_outcome}

Personal memory (focus length):
{memory_summary}

Personal memory (break length):
{break_summary}

Retrieved evidence:
{evidence_text}

Constraints:
- Return exactly 3 blocks.
- Keep the schedule realistic and personalized.
- The first block should be the primary task.
- For higher difficulty (>= 4), prefer slightly longer focus blocks if energy supports it.
- For higher urgency (>= 4), favor focus blocks that finish the task -- the user has motivation to push.
- For lower energy (<= 2), prefer shorter blocks regardless of difficulty/urgency.
- Use memory when relevant.
- Use retrieved evidence when provided.
- Do not invent unsupported advice.
- In used_evidence, include the chunk_ids that influenced the plan.
- Include a short rationale grounded in the evidence.
""".strip()


def clean_rationale_text(rationale: str) -> str:
    cleaned = RAGRetriever.sanitize_chunk_text(rationale, max_chars=0)
    cleaned = re.sub(r"\([^\)]*et al\.[^\)]*\)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\([^\)]*\b(?:19|20)\d{2}[a-z]?[^\)]*\)", "", cleaned)
    cleaned = re.sub(r"\b[A-Z][a-z]+ et al\.,? ?\(?\d{4}[a-z]?\)?", "", cleaned)
    cleaned = re.sub(r"\bused evidence\s*:\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-")
    if cleaned and cleaned[-1].isalnum():
        cleaned += "."
    return cleaned


def _extract_structured_data(response) -> Dict[str, Any]:
    message = response.choices[0].message

    if getattr(message, "refusal", None):
        raise ValueError(f"Model refusal: {message.refusal}")

    if hasattr(message, "parsed") and message.parsed:
        return message.parsed

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return json.loads(content)

    if isinstance(content, list):
        collected = []
        for item in content:
            if hasattr(item, "text") and item.text:
                collected.append(item.text)
            elif isinstance(item, dict) and "text" in item:
                collected.append(item["text"])
        if collected:
            return json.loads("".join(collected))

    raise ValueError("Could not extract structured JSON from the model response.")


def generate_personalized_llm_plan(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    memory_focus: Optional[int],
    retrieved_evidence: List[Dict[str, Any]],
    difficulty: int = 3,
    urgency: int = 3,
    model: str = "gpt-4.1-mini",
    memory_stats: Optional[Dict[str, float]] = None,
    memory_break: Optional[int] = None,
    memory_break_stats: Optional[Dict[str, float]] = None,
    enable_self_check: bool = True,
) -> Tuple[List[Dict[str, Any]], str]:
    """Generate a 3-block plan via the LLM.

    Agentic loop (when ``enable_self_check`` is true):

      1. Generate a plan with the full context (memory, retrieval).
      2. Run ``validate_plan`` against the structured output.
      3. If validation fails (block count off, break/focus out of
         range, task mismatch, etc.), regenerate ONCE with the
         specific issues passed back into the prompt as corrective
         instructions. The LLM gets a second chance to fix the plan
         it just produced.
      4. Final plan is returned with a rationale that notes whether
         a self-correction occurred.

    The retry is capped at 1 to keep latency bounded -- in practice
    the LLM almost always passes on the first try, and a second retry
    gains little. If the second attempt also fails, we accept the plan
    anyway and surface the issues in the rationale; we'd rather show
    a flawed plan than nothing.
    """
    from llm.plan_validator import validate_plan

    try:
        client = get_openai_client()

        def _one_pass(corrective_text: str = "") -> Tuple[List[Dict[str, Any]], str, list[str]]:
            user_content = build_user_prompt(
                user_id=user_id,
                task_type=task_type,
                time_of_day=time_of_day,
                energy=energy,
                last_outcome=last_outcome,
                memory_focus=memory_focus,
                retrieved_evidence=retrieved_evidence,
                difficulty=difficulty,
                urgency=urgency,
                memory_stats=memory_stats,
                memory_break=memory_break,
                memory_break_stats=memory_break_stats,
            )
            if corrective_text:
                user_content = (
                    user_content
                    + "\n\nSelf-check feedback on your previous attempt:\n"
                    + corrective_text
                    + "\n\nProduce a revised plan that fixes the listed issues."
                )

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": build_system_prompt()},
                    {"role": "user", "content": user_content},
                ],
                response_format={"type": "json_schema", "json_schema": PLAN_SCHEMA},
                temperature=0.2,
            )
            data = _extract_structured_data(response)
            local_plan, local_rationale = validate_plan_response(data, task_type)
            local_used = [item["chunk_id"] for item in data.get("used_evidence", [])]
            return local_plan, local_rationale, local_used

        # Pass 1
        plan, rationale, used_evidence = _one_pass()

        self_check_note = ""
        if enable_self_check:
            check = validate_plan(
                plan=plan,
                primary_task=task_type,
                difficulty=difficulty,
                memory_focus=memory_focus,
                memory_stats=memory_stats,
            )
            if not check.is_valid:
                # Pass 2: regenerate with corrective feedback.
                try:
                    plan, rationale, used_evidence = _one_pass(check.as_corrective_text())
                    recheck = validate_plan(
                        plan=plan,
                        primary_task=task_type,
                        difficulty=difficulty,
                        memory_focus=memory_focus,
                        memory_stats=memory_stats,
                    )
                    if recheck.is_valid:
                        self_check_note = (
                            "\n(Self-check: first plan failed validation; "
                            "regenerated and the revised plan passed.)"
                        )
                    else:
                        self_check_note = (
                            "\n(Self-check: revised plan still has issues: "
                            + "; ".join(recheck.blocking_issues[:2])
                            + ")"
                        )
                except Exception:
                    # Retry itself failed; keep the first plan.
                    self_check_note = (
                        "\n(Self-check flagged issues but the retry failed; "
                        "returning the original plan.)"
                    )

        rationale = clean_rationale_text(rationale)
        if used_evidence:
            rationale = rationale + "\nUsed evidence: " + ", ".join(used_evidence)
        if self_check_note:
            rationale = rationale + self_check_note

        return plan, rationale

    except Exception as exc:
        # Log to stderr so demos / dev can see what actually went wrong.
        # The fallback message is now honest about the failure mode.
        import sys
        import traceback

        exc_type = type(exc).__name__
        exc_msg = str(exc)
        # Print a concise one-liner + the full traceback to stderr.
        # The traceback is invaluable for diagnosing intermittent failures
        # ("openai timed out" vs. "validate_plan_response raised" vs. JSON parse).
        print(
            f"[personalized_llm_planner] LLM path failed -- falling back. "
            f"({exc_type}: {exc_msg})",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)

        plan, rationale = adaptive_planner(
            user_id,
            task_type,
            time_of_day,
            energy,
            last_outcome,
            MEMORY_PATH,
            HEURISTICS_PATH,
        )
        return (
            plan,
            rationale
            + f"\n\nLLM fallback: used the deterministic personalized planner "
            f"because the LLM call failed with {exc_type}: {exc_msg}",
        )