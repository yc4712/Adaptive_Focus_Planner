"""
Seed the demo by regenerating sample_user.json from real session data.

Run before the live demo so the memory panel for u05 (and other real
users) has the recency-weighted, conservative-estimate stats that
make the demo look interesting.

Usage:
    python -m scripts.seed_demo_memory

The output overwrites data/sample_user.json. The session log used as
input is data/real_user_sessions.json (the 49-session real dataset).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory.memory_updater import update_structured_memory  # noqa: E402

REAL_SESSIONS = ROOT / "data" / "real_user_sessions.json"
SAMPLE_USER   = ROOT / "data" / "sample_user.json"
TEMP_LOG      = ROOT / "data" / "_real_sessions_for_seed.json"


def main() -> int:
    if not REAL_SESSIONS.exists():
        print(f"Missing {REAL_SESSIONS}; aborting.")
        return 1

    sessions = json.loads(REAL_SESSIONS.read_text(encoding="utf-8"))
    # Drop outliers for the demo seed -- a 785-min "focus session" would
    # dominate the conservative estimate.
    cleaned = [
        s for s in sessions
        if not s.get("is_duration_outlier")
        and s.get("task_type") in {"coding", "writing", "reading", "admin"}
    ]
    # Also clean implausible break values (e.g. -710 or 690 min) so the
    # break aggregation doesn't recommend nonsense.
    for s in cleaned:
        b = s.get("break_minutes_before")
        if b is None:
            continue
        if not isinstance(b, (int, float)) or b < 0 or b > 90:
            s["break_minutes_before"] = None
            s["same_day_as_previous"] = False
    print(f"Using {len(cleaned)} of {len(sessions)} sessions to seed memory.")

    TEMP_LOG.write_text(json.dumps(cleaned), encoding="utf-8")
    try:
        # Use a fixed `now` so the demo memory is reproducible across runs.
        # Pick a date AFTER the real sessions so recency weighting doesn't
        # zero them out.
        fixed_now = datetime(2026, 5, 10, tzinfo=timezone.utc)
        memory = update_structured_memory(
            memory_path=SAMPLE_USER,
            session_log_path=TEMP_LOG,
            now=fixed_now,
        )
    finally:
        TEMP_LOG.unlink(missing_ok=True)

    print(f"Wrote {SAMPLE_USER} ({len(memory)} users)")
    if "u05" in memory:
        print()
        print("u05 (recommended demo subject):")
        print(json.dumps(memory["u05"], indent=2))
    else:
        print("(u05 not in result -- check if the real data uses a different ID)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
