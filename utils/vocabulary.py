"""
Vocabulary used across the planner.

All planners, the orchestrator, the simulator, and the UI share the
constants defined here. If we ever need to add another task type or
rename "first work block" to something else, this is the only file
that changes.

Note on terminology:
- We used to use absolute time of day (morning/afternoon/evening),
  but for this study we switched to *work block position* relative
  to the user's day (first/middle/late/night). This better matches
  how the data is collected (some users don't work in the morning at
  all) and is what the data-collection form asks for.
"""

from __future__ import annotations


# Task types the planner knows about. "Other" is intentionally excluded:
# we ask users to map their session to the closest of these four so the
# planner has stable categories to learn against.
TASK_TYPES: tuple[str, ...] = ("coding", "writing", "reading", "admin")

# Work block positions, relative to the user's day. The order here
# corresponds to typical positions through a working day; the simulator
# assumes (loosely) that "first" comes before "middle" comes before
# "late" comes before "night".
WORK_BLOCK_POSITIONS: tuple[str, ...] = ("first", "middle", "late", "night")

# Default scalar values used when the caller doesn't supply one.
DEFAULT_DIFFICULTY = 3
DEFAULT_URGENCY = 3
DEFAULT_ENERGY = 3
