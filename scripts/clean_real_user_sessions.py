"""
Clean the raw survey export into the schema the planner expects.

Input
-----
The raw Wenjuanxing (问卷星) export, which has the following columns
(zero-indexed, after the metadata columns the platform adds):

  6  Initials
  7  Task type
  8  Date
  9  Urgency level (1-5)
 10  Difficulty level (1-5)
 11  Energy level (1-5)
 12  Start hour (00-23)
 13  Start minute (00-59)
 14  End hour (00-23)
 15  End minute (00-59)
 16  Outcome (Completed / Interrupted / Extended / Abandoned)
 17  Interruption count
 18  Plan to start next session
 19  Notes

Output
------
- data/real_user_sessions.json:
    A list of records matching memory_updater.append_session_log's schema.
    Only sessions whose task_type is in TASK_TYPES are kept; "Others〖...〗"
    rows are routed to data/real_user_sessions_other.json instead.

- data/real_user_sessions_other.json:
    Sessions whose task_type isn't one of {coding, writing, reading, admin}.
    Kept around in case we want to add an "other" category later.

- data/real_user_id_map.json:
    initials -> anonymized user_id, so we don't store raw initials in the
    repo and so "Y.L." and "Y. L." map to the same user.

Run
---
    python -m scripts.clean_real_user_sessions \
        --xlsx /path/to/360494142_..._.xlsx \
        --out-dir data
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone  # noqa: F401
from pathlib import Path
from typing import Any

import openpyxl

from utils.vocabulary import TASK_TYPES, WORK_BLOCK_POSITIONS


# --- Vocabulary mapping -----------------------------------------------------

# Map free-text task labels to the canonical TASK_TYPES vocabulary.
TASK_TYPE_NORMALIZATION: dict[str, str] = {
    "coding":  "coding",
    "writing": "writing",
    "reading": "reading",
    "admin":   "admin",
}

OUTCOME_NORMALIZATION: dict[str, str] = {
    "completed":   "completed",
    "extended":    "extended",
    "interrupted": "interrupted",
    "abandoned":   "abandoned",
}

# Strings that mean "blank" in the survey export.
EMPTY_TOKENS = {"", "(空)", "n/a", "na", "none", "null"}

# Sessions whose computed duration is outside [MIN_MIN, MAX_MIN] minutes
# are flagged. We still emit them, but mark them as outliers so the
# downstream consumer can choose to drop them.
DURATION_MIN_MINUTES = 5
DURATION_MAX_MINUTES = 180  # 3 hours -- anything longer is almost certainly
                            # a cross-day data entry error.


# --- Helpers ---------------------------------------------------------------

def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in EMPTY_TOKENS


def _to_int(value: Any, default: int | None = None) -> int | None:
    if _is_empty(value):
        return default
    try:
        return int(str(value).strip())
    except ValueError:
        # Some interruption counts are ranges like "6-7"; take the lower bound.
        m = re.match(r"^\s*(\d+)", str(value))
        return int(m.group(1)) if m else default


def _normalize_initials(raw: str) -> str:
    """Strip whitespace and punctuation so 'Y.L.' and 'Y. L.' collapse."""
    return re.sub(r"[^a-z0-9]", "", str(raw).lower())


def _normalize_task_type(raw: str) -> str | None:
    """Return one of TASK_TYPES, or None if the row is 'Others〖...〗'."""
    if _is_empty(raw):
        return None
    text = str(raw).strip().lower()
    # "Admin (sending emails, scheduling meetings, etc.)" -> "admin"
    head = re.split(r"[\s(\[]", text, maxsplit=1)[0]
    return TASK_TYPE_NORMALIZATION.get(head)


def _normalize_outcome(raw: str) -> str | None:
    if _is_empty(raw):
        return None
    return OUTCOME_NORMALIZATION.get(str(raw).strip().lower())


def _parse_date(raw: Any) -> datetime | None:
    if _is_empty(raw):
        return None
    if isinstance(raw, datetime):
        return raw
    s = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _build_timestamp(date: datetime, hour: int, minute: int) -> datetime:
    """Combine a date with start hour/minute into a UTC ISO timestamp."""
    return datetime.combine(
        date.date(), time(hour=hour, minute=minute), tzinfo=timezone.utc,
    )


def _duration_minutes(start_h: int, start_m: int, end_h: int, end_m: int) -> int:
    """Minutes between start and end, treating end < start as cross-midnight."""
    start = start_h * 60 + start_m
    end = end_h * 60 + end_m
    diff = end - start
    if diff < 0:
        diff += 24 * 60
    return diff


def _classify_time_of_day(start_hour: int, position: int, total_in_day: int) -> str:
    """Map a session to one of WORK_BLOCK_POSITIONS.

    Rule of thumb:
      - start hour >= 21 or < 5 -> 'night' (overrides position)
      - first session of the user's date -> 'first'
      - last session of the user's date -> 'late' (if there are >= 2)
      - otherwise -> 'middle'
    """
    if start_hour >= 21 or start_hour < 5:
        return "night"
    if total_in_day == 1 or position == 0:
        return "first"
    if position == total_in_day - 1:
        return "late"
    return "middle"


# --- Main pipeline ---------------------------------------------------------

def load_rows(xlsx_path: Path) -> list[dict[str, Any]]:
    """Read the xlsx and return a list of dicts with raw values per row."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    raw_rows: list[dict[str, Any]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if all(cell is None for cell in row):
            continue
        raw_rows.append({
            "initials":           row[6],
            "task_type_raw":      row[7],
            "date_raw":           row[8],
            "urgency":            _to_int(row[9]),
            "difficulty":         _to_int(row[10]),
            "energy":             _to_int(row[11]),
            "start_hour":         _to_int(row[12]),
            "start_minute":       _to_int(row[13]),
            "end_hour":           _to_int(row[14]),
            "end_minute":         _to_int(row[15]),
            "outcome_raw":        row[16],
            "interruption_count": _to_int(row[17]),
            "plan_next":          row[18],
            "notes_raw":          row[19],
        })
    return raw_rows


def assign_user_ids(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Build initials -> stable anonymous user_id (u01, u02, ...)."""
    seen: dict[str, str] = {}
    counter = 1
    for r in rows:
        norm = _normalize_initials(r["initials"])
        if not norm:
            continue
        if norm not in seen:
            seen[norm] = f"u{counter:02d}"
            counter += 1
    return seen


def transform(rows: list[dict[str, Any]], id_map: dict[str, str]) -> tuple[
    list[dict[str, Any]],          # canonical (in-vocab) sessions
    list[dict[str, Any]],          # 'other' task type sessions
    list[dict[str, Any]],          # rejected rows (with reason)
]:
    canonical: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    # First pass: parse every row and keep the parsed records.
    parsed: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        user_id = id_map.get(_normalize_initials(r["initials"]))
        date = _parse_date(r["date_raw"])
        outcome = _normalize_outcome(r["outcome_raw"])

        # Required fields.
        missing = []
        if not user_id:
            missing.append("user_id")
        if date is None:
            missing.append("date")
        if r["start_hour"] is None or r["start_minute"] is None:
            missing.append("start_time")
        if r["end_hour"] is None or r["end_minute"] is None:
            missing.append("end_time")
        if outcome is None:
            missing.append("outcome")
        if missing:
            rejected.append({"row": idx, "reason": f"missing: {missing}", "raw": r})
            continue

        duration = _duration_minutes(
            r["start_hour"], r["start_minute"], r["end_hour"], r["end_minute"],
        )
        is_outlier = duration < DURATION_MIN_MINUTES or duration > DURATION_MAX_MINUTES

        # Build absolute datetimes so break-time calculations work cleanly
        # across midnight and across days.
        start_dt = _build_timestamp(date, r["start_hour"], r["start_minute"])
        end_dt = start_dt + timedelta(minutes=duration)

        parsed.append({
            **r,
            "user_id": user_id,
            "date":    date,
            "outcome": outcome,
            "duration_minutes": duration,
            "is_duration_outlier": is_outlier,
            "row_index": idx,
            "_start_dt": start_dt,
            "_end_dt":   end_dt,
        })

    # Second pass: per (user, date), sort by start time and assign
    # work_block_position.
    by_user_day: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in parsed:
        key = (p["user_id"], p["date"].date().isoformat())
        by_user_day[key].append(p)
    for sessions in by_user_day.values():
        sessions.sort(key=lambda s: (s["start_hour"], s["start_minute"]))
        total = len(sessions)
        for position, s in enumerate(sessions):
            s["time_of_day"] = _classify_time_of_day(
                s["start_hour"], position, total,
            )
            s["position_in_day"] = position
            s["sessions_in_day"] = total

    # Third pass: compute the break before each session.
    #
    #   break_minutes_before = (this session's start) - (same user's most
    #   recent prior session's end), in whole minutes.
    #
    # We sort each user's sessions chronologically (across days) and look
    # at the immediately preceding one. The break value is *only* set when
    # the previous session was on the same calendar date -- overnight gaps
    # are sleep, not rest, and would dominate any "average break" statistic
    # if we left them in. Cross-day and first-ever sessions both get
    # break_minutes_before = None. `same_day_as_previous` still records
    # whether a prior same-day session existed, so callers can distinguish
    # "no previous session" from "previous session was yesterday."
    by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in parsed:
        by_user[p["user_id"]].append(p)
    for sessions in by_user.values():
        sessions.sort(key=lambda s: s["_start_dt"])
        prev: dict[str, Any] | None = None
        for s in sessions:
            same_day = (
                prev is not None
                and s["date"].date() == prev["date"].date()
            )
            s["same_day_as_previous"] = same_day
            if same_day:
                gap = (s["_start_dt"] - prev["_end_dt"]).total_seconds() / 60.0
                s["break_minutes_before"] = int(round(gap))
            else:
                s["break_minutes_before"] = None
            prev = s

    # Third pass: build output records and split by task vocabulary.
    for p in parsed:
        ts = _build_timestamp(p["date"], p["start_hour"], p["start_minute"])
        task_type = _normalize_task_type(p["task_type_raw"])

        record: dict[str, Any] = {
            "timestamp":                ts.isoformat(),
            "user_id":                  p["user_id"],
            "task_type":                task_type or "other",
            "time_of_day":              p["time_of_day"],
            # No planner recommendation existed -- this is real, ungrounded
            # behavior. Use the actual minutes so the schema stays uniform
            # and downstream code can compute simple metrics.
            "recommended_focus":        p["duration_minutes"],
            "actual_sustainable_focus": p["duration_minutes"],
            "outcome":                  p["outcome"],
            "notes": ("" if _is_empty(p["notes_raw"])
                      else str(p["notes_raw"]).strip()),
            "difficulty":               p["difficulty"],
            "urgency":                  p["urgency"],
            # Extra fields the project schema doesn't require but we keep
            # for richer analysis. Memory_updater ignores unknown fields.
            "energy":                   p["energy"],
            "interruption_count":       p["interruption_count"],
            "plan_next":  ("" if _is_empty(p["plan_next"])
                           else str(p["plan_next"]).strip()),
            "is_duration_outlier":      p["is_duration_outlier"],
            # Gap between this session's start and the same user's most
            # recent prior session's end, in whole minutes. Set ONLY when
            # the prior session was on the same calendar date; otherwise
            # null (overnight/multi-day gaps are excluded so they don't
            # contaminate "average break" statistics). Also null for that
            # user's first-ever session.
            "break_minutes_before":     p.get("break_minutes_before"),
            "same_day_as_previous":     p.get("same_day_as_previous", False),
            "source":                   "real_user_survey",
        }

        if task_type in TASK_TYPES:
            canonical.append(record)
        else:
            record["original_task_label"] = str(p["task_type_raw"]).strip()
            others.append(record)

    return canonical, others, rejected


def write_outputs(
    out_dir: Path,
    canonical: list[dict[str, Any]],
    others: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    id_map: dict[str, str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_user_sessions.json").write_text(
        json.dumps(canonical, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "real_user_sessions_other.json").write_text(
        json.dumps(others, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "real_user_id_map.json").write_text(
        json.dumps(id_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "real_user_sessions_rejected.json").write_text(
        json.dumps(
            [{"row": r["row"], "reason": r["reason"]} for r in rejected],
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def print_summary(
    canonical: list[dict[str, Any]],
    others: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    id_map: dict[str, str],
) -> None:
    n_users = len({r["user_id"] for r in canonical} | {r["user_id"] for r in others})
    print(f"Distinct (anonymized) users: {n_users}")
    print(f"Initials -> user_id map size: {len(id_map)}")
    print()
    print(f"Canonical (in-vocab) sessions: {len(canonical)}")
    by_task: dict[str, int] = defaultdict(int)
    for r in canonical:
        by_task[r["task_type"]] += 1
    for t in TASK_TYPES:
        print(f"  {t:<8s}: {by_task[t]}")
    by_tod: dict[str, int] = defaultdict(int)
    for r in canonical:
        by_tod[r["time_of_day"]] += 1
    print("  by time_of_day:", dict(by_tod))
    n_outliers = sum(1 for r in canonical if r["is_duration_outlier"])
    print(f"  duration outliers (<5 or >180 min): {n_outliers}")
    same_day_breaks = [r["break_minutes_before"] for r in canonical
                       if r.get("same_day_as_previous")
                       and r.get("break_minutes_before") is not None]
    if same_day_breaks:
        same_day_breaks.sort()
        median = same_day_breaks[len(same_day_breaks) // 2]
        print(f"  within-day breaks: n={len(same_day_breaks)}, "
              f"median={median} min, "
              f"min={min(same_day_breaks)}, max={max(same_day_breaks)}")
    print()
    print(f"Other (out-of-vocab task) sessions: {len(others)}")
    print(f"Rejected rows (missing required fields): {len(rejected)}")
    if rejected:
        for r in rejected[:5]:
            print(f"  row {r['row']}: {r['reason']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", required=True, type=Path,
                        help="Path to the raw survey xlsx export")
    parser.add_argument("--out-dir", default=Path("data"), type=Path)
    args = parser.parse_args()

    rows = load_rows(args.xlsx)
    id_map = assign_user_ids(rows)
    canonical, others, rejected = transform(rows, id_map)
    write_outputs(args.out_dir, canonical, others, rejected, id_map)
    print_summary(canonical, others, rejected, id_map)
    print(f"\nWrote outputs to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
