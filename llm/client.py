from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in your environment.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for LLM and embedding features. " \
            "Install dependencies from requirements.txt."
        ) from exc
    return OpenAI(api_key=api_key)
