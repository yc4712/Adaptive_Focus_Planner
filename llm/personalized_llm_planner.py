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
        "Do not copy citation strings, DOI text, reference lists, bracketed database tags, or special symbols from the evidence. "
        "Summarize the evidence in your own words."
    )


def build_memory_summary(
    user_id: str,
    task_type: str,
    time_of_day: str,
    memory_focus: Optional[int],
) -> str:
    if memory_focus is None:
        return "No matching personal memory found."

    return (
        f"User {user_id} has a stored preference indicating that "
        f"{task_type} during {time_of_day} often works well with about "
        f"{memory_focus} minutes of focus time."
    )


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
) -> str:
    memory_summary = build_memory_summary(
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        memory_focus=memory_focus,
    )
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

Personal memory:
{memory_summary}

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
) -> Tuple[List[Dict[str, Any]], str]:
    try:
        client = get_openai_client()

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": build_system_prompt()},
                {
                    "role": "user",
                    "content": build_user_prompt(
                        user_id=user_id,
                        task_type=task_type,
                        time_of_day=time_of_day,
                        energy=energy,
                        last_outcome=last_outcome,
                        memory_focus=memory_focus,
                        retrieved_evidence=retrieved_evidence,
                        difficulty=difficulty,
                        urgency=urgency,
                    ),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": PLAN_SCHEMA,
            },
            temperature=0.2,
        )

        data = _extract_structured_data(response)
        plan, rationale = validate_plan_response(data, task_type)
        rationale = clean_rationale_text(rationale)

        used_evidence = data.get("used_evidence", [])
        if used_evidence:
            rationale = (
                rationale
                + "\nUsed evidence: "
                + ", ".join(item["chunk_id"] for item in used_evidence)
            )

        return plan, rationale

    except Exception:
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
            + "\nLLM fallback: used the deterministic personalized planner "
            "because the LLM client or API response was unavailable.",
        )