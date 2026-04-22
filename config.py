from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MEMORY_PATH = DATA_DIR / "sample_user.json"
HEURISTICS_PATH = DATA_DIR / "heuristics.json"
KNOWLEDGE_CORPUS_PATH = DATA_DIR / "knowledge_corpus.json"
SESSION_LOG_PATH = DATA_DIR / "user_sessions.json"
EMBEDDING_CACHE_DIR = DATA_DIR / "embedding_cache"
EMBEDDING_CACHE_DIR.mkdir(exist_ok=True)
KNOWLEDGE_EMBEDDINGS_PATH = EMBEDDING_CACHE_DIR / "knowledge_embeddings.json"
MEMORY_EMBEDDINGS_PATH = EMBEDDING_CACHE_DIR / "memory_embeddings.json"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_PLANNER_MODEL = "gpt-4.1-mini"
