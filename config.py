from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MEMORY_PATH = DATA_DIR / "sample_users.json"
HEURISTICS_PATH = DATA_DIR / "heuristics.json"