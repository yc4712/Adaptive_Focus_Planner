"""Structural tests for agent_loop.py façade.

Network-dependent paths (research, decide-with-LLM) aren't tested here
- they're tested implicitly by the full eval runs. This file covers the
non-network pieces.
"""

from agent_loop import (
    AgentContext,
    AgentDecision,
    AgentState,
    FocusPlannerAgent,
)


def test_agent_context_defaults():
    ctx = AgentContext(
        user_id="u1", task_type="coding", time_of_day="first", energy=4,
    )
    assert ctx.difficulty == 3
    assert ctx.urgency == 3
    assert ctx.last_outcome == "completed"


def test_agent_context_passes_all_fields():
    ctx = AgentContext(
        user_id="u1", task_type="writing", time_of_day="late",
        energy=3, difficulty=4, urgency=5, last_outcome="interrupted",
    )
    assert ctx.task_type == "writing"
    assert ctx.difficulty == 4
    assert ctx.urgency == 5
    assert ctx.last_outcome == "interrupted"


def test_agent_state_defaults_to_empty():
    state = AgentState()
    assert state.memory_focus is None
    assert state.memory_stats is None
    assert state.retrieved_evidence == []
    assert state.rag_query == ""


def test_agent_perceive_returns_context():
    agent = FocusPlannerAgent()
    ctx = agent.perceive(
        user_id="u1", task_type="reading", time_of_day="middle",
        energy=2, difficulty=2, urgency=1, last_outcome="completed",
    )
    assert isinstance(ctx, AgentContext)
    assert ctx.user_id == "u1"
    assert ctx.task_type == "reading"


def test_agent_recall_returns_tuple_for_unknown_user():
    agent = FocusPlannerAgent()
    ctx = agent.perceive(
        user_id="never_seen_user", task_type="coding", time_of_day="first",
        energy=4, difficulty=3, urgency=3, last_outcome="completed",
    )
    mf, ms = agent.recall(ctx)
    assert mf is None
    assert ms is None


def test_agent_decide_offline_uses_adaptive_planner():
    """With use_llm=False, decide() falls back to adaptive_planner."""
    agent = FocusPlannerAgent()
    ctx = agent.perceive(
        user_id="u1", task_type="coding", time_of_day="first",
        energy=4, difficulty=3, urgency=3, last_outcome="completed",
    )
    state = AgentState()
    plan, rationale = agent.decide(ctx, state, use_llm=False)
    assert isinstance(plan, list)
    assert len(plan) == 3
    assert all("focus" in b for b in plan)
    assert isinstance(rationale, str)
    assert len(rationale) > 0


def test_agent_decision_holds_used_tools():
    decision = AgentDecision(
        plan=[{"focus": 25, "break": 5, "task": "coding"}],
        rationale="test",
        used_tools=["memory", "rag_retrieval", "llm"],
        state=AgentState(),
    )
    assert "memory" in decision.used_tools
    assert "llm" in decision.used_tools
