"""Project-wide configuration constants.

Only paths and defaults that are used by other modules. If you find
yourself adding something here that nothing else imports, put it in
the module that uses it instead.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# User data
MEMORY_PATH = DATA_DIR / "sample_user.json"
SESSION_LOG_PATH = DATA_DIR / "user_sessions.json"
HEURISTICS_PATH = DATA_DIR / "heuristics.json"

# LLM defaults (only embeddings are referenced by name; the chat model
# is hard-coded inside personalized_llm_planner)
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
