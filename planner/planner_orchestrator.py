from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from config import HEURISTICS_PATH, KNOWLEDGE_CORPUS_PATH, MEMORY_PATH, SESSION_LOG_PATH
from llm.generic_llm_planner import generate_generic_llm_plan
from llm.personalized_llm_planner import generate_personalized_llm_plan
from memory.memory_store import format_memory_for_prompt, get_memory_focus, retrieve_memory
from planner import adaptive_planner, fixed_long_focus, fixed_pomodoro, rule_based_planner
from retrieval.heuristic_retriever import retrieve_knowledge
from utils import load_json


@dataclass
class PlannerResult:
    plan: list[dict[str, Any]]
    rationale: str
    planner_type: str
    status: str = 'ok'


def _run_planner(planner_type: str, planner_fn, *args, **kwargs) -> PlannerResult:
    try:
        result = planner_fn(*args, **kwargs)
        if isinstance(result, tuple):
            plan, rationale = result
        else:
            plan, rationale = result, f'{planner_type} planner completed successfully.'
        return PlannerResult(plan=plan, rationale=rationale, planner_type=planner_type)
    except Exception as error:
        return PlannerResult(plan=[], 
                             rationale=f'{planner_type} planner failed: {error}', 
                             planner_type=planner_type, status='error')


def build_planner_bundle(user_id: str, 
                         task_type: str, 
                         time_of_day: str,
                         energy: int, 
                         last_outcome: str) -> dict[str, Any]:
    memory = load_json(MEMORY_PATH, {})
    memory_focus = get_memory_focus(memory, user_id, task_type, time_of_day)
    memory_items = retrieve_memory(memory_path=MEMORY_PATH, 
                                   session_path=SESSION_LOG_PATH, 
                                   user_id=user_id, 
                                   task_type=task_type, 
                                   time_of_day=time_of_day, 
                                   energy=energy, 
                                   last_outcome=last_outcome)
    knowledge_items = retrieve_knowledge(corpus_path=KNOWLEDGE_CORPUS_PATH, 
                                         task_type=task_type, 
                                         time_of_day=time_of_day, 
                                         energy=energy, 
                                         last_outcome=last_outcome)
    results = {
        'fixed_25': _run_planner('fixed_25', fixed_pomodoro, task_type),
        'fixed_50': _run_planner('fixed_50', fixed_long_focus, task_type),
        'rule_based': _run_planner('rule_based', rule_based_planner, 
                                   task_type, time_of_day, energy, last_outcome),
        'hardcoded_personalized': _run_planner('hardcoded_personalized', adaptive_planner, 
                                               user_id, task_type, time_of_day, energy, 
                                               last_outcome, MEMORY_PATH, HEURISTICS_PATH),
        'generic_llm': _run_planner('generic_llm', generate_generic_llm_plan, user_id, task_type, 
                                    time_of_day, energy, last_outcome),
        'personalized_llm': _run_planner('personalized_llm', generate_personalized_llm_plan, 
                                         user_id, task_type, time_of_day, energy, last_outcome, 
                                         memory_focus, [item['text'] for item in knowledge_items]),
    }
    bundle = {key: asdict(value) for key, value in results.items()}
    bundle['evidence'] = {'memory_focus': memory_focus, 'memory_items': memory_items, 
                          'knowledge_items': knowledge_items, 
                          'memory_summary': format_memory_for_prompt(memory_items)}
    return bundle