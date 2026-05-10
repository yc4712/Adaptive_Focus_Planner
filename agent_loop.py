"""
Agent loop façade.

The system is already structured as an agent: it perceives context,
queries tools (memory, retrieval), decides on a plan, observes the
outcome, and updates its beliefs. This module wraps the existing
components in a single class that makes the loop explicit -- useful
for the architecture diagram, useful for the demo, useful for the
writeup.

Nothing new is computed here. The loop is:

    perceive  -> read user/task/time/energy/difficulty/urgency
    recall    -> query structured memory (tool 1)
    research  -> query RAG retriever (tool 2)
    decide    -> ask LLM for a 3-block plan, given memory + evidence
    act       -> return plan to user; user executes block 1
    observe   -> user reports outcome (focus minutes, label, interruption)
    learn     -> append to session log, update structured memory
    revise    -> regenerate or light-touch the remaining plan

Each step maps to a public method below. The existing planners,
memory_updater, retriever, and replanning_agent stay where they are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import HEURISTICS_PATH, MEMORY_PATH, SESSION_LOG_PATH
from llm.personalized_llm_planner import generate_personalized_llm_plan
from memory.memory_store import (
    get_memory_focus,
    get_memory_stats,
)
from planner.adaptive_planner import adaptive_planner
from planner.replanning_agent import replan_after_feedback
from retrieval.retriever import RAGRetriever
from utils.io import load_json


@dataclass
class AgentContext:
    """What the agent perceives at the start of a planning step."""
    user_id: str
    task_type: str
    time_of_day: str
    energy: int
    difficulty: int = 3
    urgency: int = 3
    last_outcome: str = "completed"


@dataclass
class AgentState:
    """What the agent has gathered before deciding."""
    memory_focus: int | None = None
    memory_stats: dict[str, float] | None = None
    retrieved_evidence: list[dict[str, Any]] = field(default_factory=list)
    rag_query: str = ""


@dataclass
class AgentDecision:
    """The output of a single planning step."""
    plan: list[dict[str, Any]]
    rationale: str
    used_tools: list[str]
    state: AgentState


class FocusPlannerAgent:
    """Orchestrates one perception/decision/learning cycle.

    Designed so the demo (and the architecture diagram) can show each
    step as a labeled box, with the same code that runs in production.
    """

    def __init__(
        self,
        memory_path: Path = MEMORY_PATH,
        session_log_path: Path = SESSION_LOG_PATH,
        heuristics_path: Path = HEURISTICS_PATH,
        retriever: RAGRetriever | None = None,
    ) -> None:
        self.memory_path = memory_path
        self.session_log_path = session_log_path
        self.heuristics_path = heuristics_path
        self._retriever = retriever

    # -- step 1: perceive ----------------------------------------------------

    def perceive(self, **fields: Any) -> AgentContext:
        return AgentContext(**fields)

    # -- step 2: recall (tool: structured memory) ---------------------------

    def recall(self, ctx: AgentContext) -> tuple[int | None, dict | None]:
        memory = load_json(self.memory_path, {})
        memory_focus = get_memory_focus(memory, ctx.user_id, ctx.task_type, ctx.time_of_day)
        memory_stats = get_memory_stats(memory, ctx.user_id, ctx.task_type, ctx.time_of_day)
        return memory_focus, memory_stats

    # -- step 3: research (tool: RAG over papers) ---------------------------

    def research(self, ctx: AgentContext, top_k: int = 5) -> tuple[str, list[dict]]:
        if self._retriever is None:
            self._retriever = RAGRetriever()
        debug = self._retriever.retrieve_with_debug(
            {
                "task_type": ctx.task_type,
                "time_of_day": ctx.time_of_day,
                "energy_level": ctx.energy,
                "last_outcome": ctx.last_outcome,
                "difficulty": ctx.difficulty,
                "urgency": ctx.urgency,
                "notes": f"user {ctx.user_id} planning next 3 work/break blocks",
            },
            top_k=top_k,
            fetch_k=15,
        )
        return debug["query"], debug["final_evidence"]

    # -- step 4: decide ------------------------------------------------------

    def decide(
        self,
        ctx: AgentContext,
        state: AgentState,
        use_llm: bool = True,
    ) -> tuple[list[dict[str, Any]], str]:
        if use_llm:
            return generate_personalized_llm_plan(
                user_id=ctx.user_id,
                task_type=ctx.task_type,
                time_of_day=ctx.time_of_day,
                energy=ctx.energy,
                last_outcome=ctx.last_outcome,
                memory_focus=state.memory_focus,
                retrieved_evidence=state.retrieved_evidence,
                difficulty=ctx.difficulty,
                urgency=ctx.urgency,
                memory_stats=state.memory_stats,
            )
        return adaptive_planner(
            user_id=ctx.user_id,
            task_type=ctx.task_type,
            time_of_day=ctx.time_of_day,
            energy=ctx.energy,
            last_outcome=ctx.last_outcome,
            memory_path=self.memory_path,
            heuristics_path=self.heuristics_path,
            session_log_path=self.session_log_path,
        )

    # -- step 5: revise ------------------------------------------------------

    def revise(
        self,
        planner_type: str,
        current_plan: list[dict[str, Any]],
        ctx: AgentContext,
        feedback_outcome: str,
        actual_sustainable_focus: int,
        notes: str = "",
        interruption_minutes: int = 0,
    ) -> tuple[list[dict[str, Any]], str]:
        return replan_after_feedback(
            planner_type=planner_type,
            current_plan=current_plan,
            user_id=ctx.user_id,
            task_type=ctx.task_type,
            time_of_day=ctx.time_of_day,
            energy=ctx.energy,
            feedback_outcome=feedback_outcome,
            actual_sustainable_focus=actual_sustainable_focus,
            notes=notes,
            interruption_minutes=interruption_minutes,
            difficulty=ctx.difficulty,
            urgency=ctx.urgency,
        )

    # -- one-shot end-to-end planning step ----------------------------------

    def plan(self, use_llm: bool = True, **fields: Any) -> AgentDecision:
        """Run perceive -> recall -> research -> decide as one call."""
        ctx = self.perceive(**fields)
        used: list[str] = ["memory"]
        memory_focus, memory_stats = self.recall(ctx)
        used.append("rag_retrieval")
        rag_query, retrieved = self.research(ctx)
        state = AgentState(
            memory_focus=memory_focus,
            memory_stats=memory_stats,
            retrieved_evidence=retrieved,
            rag_query=rag_query,
        )
        plan, rationale = self.decide(ctx, state, use_llm=use_llm)
        if use_llm:
            used.append("llm")
        return AgentDecision(plan=plan, rationale=rationale, used_tools=used, state=state)

    def step(
        self,
        prior_decision: AgentDecision,
        ctx: AgentContext,
        feedback_outcome: str,
        actual_sustainable_focus: int,
        notes: str = "",
        interruption_minutes: int = 0,
        planner_type: str = "llm_full",
    ) -> AgentDecision:
        """One full feedback-and-revise step."""
        plan, rationale = self.revise(
            planner_type=planner_type,
            current_plan=prior_decision.plan,
            ctx=ctx,
            feedback_outcome=feedback_outcome,
            actual_sustainable_focus=actual_sustainable_focus,
            notes=notes,
            interruption_minutes=interruption_minutes,
        )
        memory_focus, memory_stats = self.recall(ctx)
        new_state = AgentState(
            memory_focus=memory_focus,
            memory_stats=memory_stats,
            retrieved_evidence=prior_decision.state.retrieved_evidence,
            rag_query=prior_decision.state.rag_query,
        )
        return AgentDecision(
            plan=plan,
            rationale=rationale,
            used_tools=["memory_updater", "memory", "rag_retrieval", "llm"],
            state=new_state,
        )
