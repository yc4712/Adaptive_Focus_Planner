from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from utils import load_json, save_json


def append_session_log(
    session_log_path: Path,
    user_id: str,
    task_type: str,
    time_of_day: str,
    recommended_focus: int,
    actual_sustainable_focus: int,
    outcome: str,
    notes: str = "",
) -> dict[str, Any]:
    logs = load_json(session_log_path, [])
    record = {
        "user_id": user_id,
        "task_type": task_type,
        "time_of_day": time_of_day,
        "recommended_focus": int(recommended_focus),
        "actual_sustainable_focus": int(actual_sustainable_focus),
        "outcome": outcome,
        "notes": notes,
    }
    logs.append(record)
    save_json(session_log_path, logs)
    return record


def update_structured_memory(
    memory_path: Path,
    session_log_path: Path,
) -> dict[str, dict[str, int]]:
    memory = load_json(memory_path, {})
    logs: list[dict[str, Any]] = load_json(session_log_path, [])

    grouped: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for log in logs:
        if log.get("outcome") not in {"completed", "extended"}:
            continue
        key = (log["user_id"], f"{log['task_type']}_{log['time_of_day']}")
        grouped[key].append(int(log["actual_sustainable_focus"]))

    for (user_id, key), values in grouped.items():
        memory.setdefault(user_id, {})
        memory[user_id][key] = round(sum(values) / len(values))

    save_json(memory_path, memory)
    return memory
