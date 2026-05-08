from __future__ import annotations

from pathlib import Path
from typing import Any

from retrieval.embed_index import rank_by_similarity
from utils.io import load_json


def load_user_profiles(memory_path: Path) -> dict[str, Any]:
    data = load_json(memory_path, default={})
    if not isinstance(data, dict):
        raise ValueError("sample_users.json must contain a dictionary.")
    return data


def load_user_sessions(session_path: Path) -> list[dict[str, Any]]:
    data = load_json(session_path, default=[])
    if not isinstance(data, list):
        raise ValueError("user_sessions.json must contain a list.")
    return data


def get_memory_focus(
    memory_data: dict[str, Any],
    user_id: str,
    task_type: str,
    time_of_day: str,
) -> int | None:
    user_memory = memory_data.get(user_id, {})
    if not isinstance(user_memory, dict):
        return None

    key = f"{task_type}_{time_of_day}"
    value = user_memory.get(key)

    if isinstance(value, int):
        return value
    return None
    

def get_memory_break(
    memory_data: dict[str, Any],
    user_id: str,
    task_type: str,
    time_of_day: str,
) -> tuple[int | None, dict[str, float] | None]:
    """Return (recommended_break_minutes, stats) for a (user, task, time)
    cell, or (None, None) if there's no within-day break evidence yet.
 
    The stats dict has the same shape as get_memory_stats: mean, std,
    n_eff. The recommendation is `mean + SAFETY_K * std` (clipped) -- we
    err long because under-resting hurts the next block.
    """
    user_memory = memory_data.get(user_id, {})
    if not isinstance(user_memory, dict):
        return None, None
    base = f"{task_type}_{time_of_day}"
    rec = user_memory.get(f"{base}_break")
    stats = user_memory.get(f"{base}_break_stats")
    rec = rec if isinstance(rec, int) else None
    stats = stats if isinstance(stats, dict) else None
    return rec, stats


def get_memory_stats(
    memory_data: dict[str, Any],
    user_id: str,
    task_type: str,
    time_of_day: str,
) -> dict[str, float] | None:
    """Return the {mean, std, n_eff} dict for a (user, task, time) cell.
 
    These are the same stats `memory_updater.update_structured_memory`
    writes alongside the bare conservative point estimate. Surfacing them
    lets downstream consumers (notably the LLM prompt) reason about how
    much evidence the recommendation is based on.
    """
    user_memory = memory_data.get(user_id, {})
    if not isinstance(user_memory, dict):
        return None
    stats = user_memory.get(f"{task_type}_{time_of_day}_stats")
    if isinstance(stats, dict):
        return stats
    return None
    

def build_memory_items(
    memory_data: dict[str, Any],
    session_logs: list[dict[str, Any]],
    user_id: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    user_memory = memory_data.get(user_id, {})
    if isinstance(user_memory, dict):
        for key, value in user_memory.items():
            if not isinstance(value, int):
                continue

            parts = key.split("_", maxsplit=1)
            if len(parts) == 2:
                task_type, time_of_day = parts
            else:
                task_type, time_of_day = key, "unknown"

            text = (
                f"user_id={user_id}; "
                f"task_type={task_type}; "
                f"time_of_day={time_of_day}; "
                f"preferred_focus={value}"
            )
            items.append(
                {
                    "id": f"memory_{user_id}_{key}",
                    "text": text,
                    "kind": "profile_memory",
                }
            )

    for idx, session in enumerate(session_logs):
        if session.get("user_id") != user_id:
            continue

        task_type = str(session.get("task_type", "unknown"))
        time_of_day = str(session.get("time_of_day", "unknown"))
        actual_focus = session.get("actual_sustainable_focus")
        outcome = str(session.get("outcome", "unknown"))

        text = (
            f"user_id={user_id}; "
            f"task_type={task_type}; "
            f"time_of_day={time_of_day}; "
            f"actual_focus={actual_focus}; "
            f"outcome={outcome}"
        )
        items.append(
            {
                "id": f"session_{user_id}_{idx}",
                "text": text,
                "kind": "session_log",
            }
        )

    return items


def format_memory_for_prompt(memory_items: list[dict[str, Any]]) -> str:
    if not memory_items:
        return "No relevant memory found."
    return " ".join(f"- {item['text']}" for item in memory_items)


def retrieve_memory(
    memory_path: Path,
    session_path: Path,
    user_id: str,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    memory_data = load_user_profiles(memory_path)
    session_logs = load_user_sessions(session_path)
    memory_items = build_memory_items(memory_data, session_logs, user_id=user_id)

    if not memory_items:
        return []

    query = (
        f"user_id={user_id}; "
        f"task_type={task_type}; "
        f"time_of_day={time_of_day}; "
        f"energy={energy}; "
        f"last_outcome={last_outcome}"
    )

    return rank_by_similarity(
        query_text=query,
        candidate_items=memory_items,
        top_k=top_k,
    )