from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from config import DEFAULT_EMBEDDING_MODEL, KNOWLEDGE_EMBEDDINGS_PATH
from utils import load_json, save_json

EmbeddingCache = dict[str, list[float]]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


def _norm(a: list[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    denom = _norm(a) * _norm(b)
    if denom == 0:
        return 0.0
    return _dot(a, b) / denom


def load_cache(path: Path) -> EmbeddingCache:
    return load_json(path, {})


def save_cache(path: Path, cache: EmbeddingCache) -> None:
    save_json(path, cache)


def keyword_score(query: str, text: str) -> float:
    q_words = {w for w in query.lower().replace(';', ' ').replace('=', ' ').split() if w}
    t_words = {w for w in text.lower().replace(';', ' ').replace('=', ' ').split() if w}
    if not q_words:
        return 0.0
    return len(q_words & t_words) / len(q_words)

def _get_openai_client_or_none():
    try:
        from llm.client import get_openai_client
        return get_openai_client()
    except Exception:
        return None

def embed_texts(
    texts: list[str],
    cache_path: Path,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> EmbeddingCache:
    cache = load_cache(cache_path)
    missing = [text for text in texts if text not in cache]

    if missing:
        client = _get_openai_client_or_none()
        if client is None:
            raise RuntimeError("OpenAI embeddings are unavailable.")
        response = client.embeddings.create(model=model, input=missing)
        for text, item in zip(missing, response.data, strict=False):
            cache[text] = item.embedding
        save_cache(cache_path, cache)

    return {text: cache[text] for text in texts if text in cache}

def get_embedding(
        text: str, 
        cache_path: Path = KNOWLEDGE_EMBEDDINGS_PATH, 
        model: str = DEFAULT_EMBEDDING_MODEL) -> list[float]:
    return embed_texts([text], cache_path=cache_path, model=model)[text]

def semantic_rank(
    query: str,
    items: list[dict[str, Any]],
    text_key: str,
    cache_path: Path,
    top_k: int = 3,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    if not items:
        return []
    item_texts = [str(item[text_key]) for item in items]
    item_embeddings = embed_texts(item_texts, cache_path=cache_path, model=model)
    query_embedding = embed_texts([query], cache_path=cache_path, model=model)[query]
    scored: list[dict[str, Any]] = []
    for item in items:
        text = str(item[text_key])
        embedding = item_embeddings.get(text)
        if embedding is None:
            continue
        enriched = dict(item)
        enriched['score'] = round(float(cosine_similarity(query_embedding, embedding)), 4)
        scored.append(enriched)
    scored.sort(key=lambda value: value['score'], reverse=True)
    return scored[:top_k]

def lexical_rank(
        query_text: str, 
        candidate_items: list[dict[str, Any]], 
        text_key: str = 'text', 
        top_k: int = 3) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for item in candidate_items:
        enriched = dict(item)
        enriched['score'] = round(float(keyword_score(query_text, str(item[text_key]))), 4)
        scored.append(enriched)
    scored.sort(key=lambda value: value['score'], reverse=True)
    return scored[:top_k]


def rank_by_similarity(
        query_text: str, 
        candidate_items: list[dict[str, Any]], 
        text_key: str = 'text', 
        top_k: int = 3, 
        cache_path: Path | None = None, 
        model: str = DEFAULT_EMBEDDING_MODEL) -> list[dict[str, Any]]:
    if not candidate_items:
        return []
    resolved_cache_path = cache_path or KNOWLEDGE_EMBEDDINGS_PATH
    try:
        return semantic_rank(query_text, candidate_items, 
                             text_key, resolved_cache_path, top_k, model)
    except Exception:
        return lexical_rank(query_text, candidate_items, text_key, top_k)