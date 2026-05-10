from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from config import HEURISTICS_PATH, MEMORY_PATH, SESSION_LOG_PATH
from llm.personalized_llm_planner import generate_personalized_llm_plan
from memory.memory_store import format_memory_for_prompt, get_memory_focus, retrieve_memory
from planner import adaptive_planner, fixed_long_focus, fixed_pomodoro, rule_based_planner
from retrieval.retriever import RAGRetriever
from utils import load_json


@dataclass
class PlannerResult:
    plan: list[dict[str, Any]]
    rationale: str
    planner_type: str
    status: str = "ok"


def _run_planner(
    planner_type: str,
    planner_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> PlannerResult:
    """Run a planner safely, wrapping any error into the result object."""
    try:
        result = planner_fn(*args, **kwargs)
        if isinstance(result, tuple):
            plan, rationale = result
        else:
            plan, rationale = result, f"{planner_type} planner completed successfully."
        return PlannerResult(plan=plan, rationale=rationale, planner_type=planner_type)
    except Exception as error:
        return PlannerResult(
            plan=[],
            rationale=f"{planner_type} planner failed: {error}",
            planner_type=planner_type,
            status="error",
        )


# Ablation: each of these runs the same generate_personalized_llm_plan with a
# different combination of (memory, retrieved evidence). Same prompt scaffolding,
# same model -- only the inputs vary, which is what makes it a clean ablation.
ABLATION_VARIANTS: tuple[tuple[str, bool, bool], ...] = (
    ("llm_only",      False, False),
    ("llm_memory",    True,  False),
    ("llm_retrieval", False, True),
    ("llm_full",      True,  True),
)


def build_planner_bundle(
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    difficulty: int = 3,
    urgency: int = 3,
) -> dict[str, Any]:
    """
    Generate plans from every planner variant for the given context.

    `difficulty` is a 1-5 self-report of expected task difficulty.
    `urgency` is a 1-5 self-report of deadline pressure.

    Both default to 3 (neutral) and are threaded through to the LLM
    planners and the rule-based planner. Fixed-timer baselines ignore
    them on purpose.
    """
    # ---- shared signals ----------------------------------------------------
    memory = load_json(MEMORY_PATH, {})
    memory_focus = get_memory_focus(memory, user_id, task_type, time_of_day)

    memory_items = retrieve_memory(
        memory_path=MEMORY_PATH,
        session_path=SESSION_LOG_PATH,
        user_id=user_id,
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
    )

    rag_retriever = RAGRetriever(
        chunks_path="data/processed/processed_chunks.json",
        embeddings_path="data/processed/chunk_embeddings.json",
        model="text-embedding-3-small",
    )
    rag_context = {
        "task_type": task_type,
        "time_of_day": time_of_day,
        "energy_level": energy,
        "last_outcome": last_outcome,
        "difficulty": difficulty,
        "urgency": urgency,
        "notes": f"user {user_id} planning next 3 work/break blocks",
    }
    rag_debug = rag_retriever.retrieve_with_debug(rag_context, top_k=5, fetch_k=15)
    rag_evidence = rag_debug["final_evidence"]

    # ---- non-LLM baselines -------------------------------------------------
    results: dict[str, PlannerResult] = {
        "fixed_25": _run_planner("fixed_25", fixed_pomodoro, task_type),
        "fixed_50": _run_planner("fixed_50", fixed_long_focus, task_type),
        "rule_based": _run_planner(
            "rule_based",
            rule_based_planner,
            task_type, time_of_day, energy, last_outcome,
            difficulty, urgency,
        ),
        "hardcoded_personalized": _run_planner(
            "hardcoded_personalized",
            adaptive_planner,
            user_id, task_type, time_of_day, energy, last_outcome,
            MEMORY_PATH, HEURISTICS_PATH,
        ),
    }

    # ---- LLM ablation variants --------------------------------------------
    for key, use_memory, use_retrieval in ABLATION_VARIANTS:
        results[key] = _run_planner(
            key,
            generate_personalized_llm_plan,
            user_id=user_id,
            task_type=task_type,
            time_of_day=time_of_day,
            energy=energy,
            last_outcome=last_outcome,
            memory_focus=memory_focus if use_memory else None,
            retrieved_evidence=rag_evidence if use_retrieval else [],
            difficulty=difficulty,
            urgency=urgency,
        )

    bundle = {key: asdict(value) for key, value in results.items()}
    bundle["evidence"] = {
        "memory_focus": memory_focus,
        "memory_items": memory_items,
        "memory_summary": format_memory_for_prompt(memory_items),
        "rag_query": rag_debug["query"],
        "rag_evidence": rag_evidence,
        "difficulty": difficulty,
        "urgency": urgency,
    }
    return bundle
