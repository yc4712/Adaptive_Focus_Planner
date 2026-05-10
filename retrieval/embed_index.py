"""
Embedding index over a chunked text corpus.

Two pieces:

- EmbeddingIndex: builds and queries an embedding index over the
  processed_chunks.json corpus. The bulk of the work happens in build_index,
  which now batches the OpenAI embeddings API calls.

- rank_by_similarity / lexical_rank: small free-function helpers used by
  modules that need to rank a short ad-hoc list of items against a query
  (memory_store.py uses this for memory items). These are intentionally
  separate from the corpus-level index.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

from dotenv import load_dotenv

# Loaded once at import time, not per-instance.
load_dotenv()

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64  # OpenAI accepts up to 2048; 64 is a safe default


# ---------------------------------------------------------------------------
# OpenAI client + embedding helpers
# ---------------------------------------------------------------------------

def _build_openai_client():
    """
    Lazy import of openai so that retrieval can be imported in environments
    that don't have the package installed (e.g. CI for offline tests).
    Raises RuntimeError on any setup problem.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "openai package is not installed. Install with `pip install openai`."
        ) from exc

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env or environment."
        )
    return OpenAI(api_key=api_key)


def _embed_batch(
    client,
    texts: Sequence[str],
    model: str,
) -> list[list[float]]:
    """Embed a batch of texts in one API call. Empty strings get [] back."""
    nonempty_indices = [i for i, t in enumerate(texts) if t.strip()]
    if not nonempty_indices:
        return [[] for _ in texts]

    nonempty_texts = [texts[i] for i in nonempty_indices]
    response = client.embeddings.create(model=model, input=nonempty_texts)

    embeddings: list[list[float]] = [[] for _ in texts]
    for idx, item in zip(nonempty_indices, response.data):
        embeddings[idx] = list(item.embedding)
    return embeddings


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# EmbeddingIndex
# ---------------------------------------------------------------------------

class EmbeddingIndex:
    """
    Loads/saves a flat list of chunk embeddings aligned with processed_chunks.json.

    The cached file stores the model name and chunk count so a stale cache
    (different model, or chunks rebuilt) is detected on load instead of
    silently returning misaligned results.
    """

    def __init__(
        self,
        chunks_path: str | Path = "data/processed/processed_chunks.json",
        embeddings_path: str | Path = "data/processed/chunk_embeddings.json",
        model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.embeddings_path = Path(embeddings_path)
        self.model = model

        self._client = None
        self.chunks: list[dict[str, Any]] = []
        self.embeddings: list[list[float]] = []

    # Lazily build the OpenAI client so importing this module doesn't fail
    # if OPENAI_API_KEY isn't set (handy for tests).
    @property
    def client(self):
        if self._client is None:
            self._client = _build_openai_client()
        return self._client

    # ----- chunk + embedding I/O -------------------------------------------

    def load_chunks(self) -> list[dict[str, Any]]:
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"Chunk file not found: {self.chunks_path}")
        with self.chunks_path.open("r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        return self.chunks

    def _save_embeddings(self) -> None:
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "chunks_path": str(self.chunks_path),
            "count": len(self.embeddings),
            "embeddings": self.embeddings,
        }
        with self.embeddings_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    def _load_cached_embeddings(self) -> bool:
        """
        Try to load cached embeddings. Returns True only if the cache is
        consistent with the current chunks + model.
        """
        if not self.embeddings_path.exists():
            return False

        with self.embeddings_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        cached_model = payload.get("model")
        cached_embeddings = payload.get("embeddings", [])

        if cached_model != self.model:
            print(
                f"Cached embeddings used model '{cached_model}', "
                f"current model is '{self.model}'. Rebuilding."
            )
            return False
        if len(cached_embeddings) != len(self.chunks):
            print(
                f"Cached embeddings count ({len(cached_embeddings)}) does not "
                f"match chunks count ({len(self.chunks)}). Rebuilding."
            )
            return False

        self.embeddings = cached_embeddings
        return True

    # ----- embedding ---------------------------------------------------------

    def embed_text(self, text: str) -> list[float]:
        return _embed_batch(self.client, [text], self.model)[0]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many texts, batched."""
        results: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = list(texts[start : start + EMBEDDING_BATCH_SIZE])
            results.extend(_embed_batch(self.client, batch, self.model))
        return results

    # ----- build + search ----------------------------------------------------

    def build_index(self, force_rebuild: bool = False) -> None:
        if not self.chunks:
            self.load_chunks()

        if not force_rebuild and self._load_cached_embeddings():
            print(f"Loaded cached embeddings for {len(self.embeddings)} chunks")
            return

        chunk_texts = [str(c.get("text", "")).strip() for c in self.chunks]
        total = len(chunk_texts)

        self.embeddings = []
        for start in range(0, total, EMBEDDING_BATCH_SIZE):
            batch = chunk_texts[start : start + EMBEDDING_BATCH_SIZE]
            self.embeddings.extend(_embed_batch(self.client, batch, self.model))
            done = min(start + EMBEDDING_BATCH_SIZE, total)
            print(f"Embedded {done}/{total} chunks")

        self._save_embeddings()
        print(f"Saved embeddings to {self.embeddings_path}")

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        if not self.chunks:
            self.load_chunks()
        if not self.embeddings:
            self.build_index()

        query_embedding = self.embed_text(query)

        scored = [
            (cosine_similarity(query_embedding, emb), chunk)
            for chunk, emb in zip(self.chunks, self.embeddings)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        results: list[dict[str, Any]] = []
        for rank, (score, chunk) in enumerate(scored[:top_k], start=1):
            enriched = dict(chunk)
            enriched["score"] = score
            enriched["rank"] = rank
            results.append(enriched)
        return results


# ---------------------------------------------------------------------------
# Free-function ranking helpers (used by memory_store.py)
# ---------------------------------------------------------------------------

def keyword_score(query: str, text: str) -> float:
    """Crude lexical overlap score, 0.0–1.0."""
    def tokens(s: str) -> set[str]:
        return {w for w in s.lower().replace(";", " ").replace("=", " ").split() if w}

    q_words = tokens(query)
    if not q_words:
        return 0.0
    return len(q_words & tokens(text)) / len(q_words)


def lexical_rank(
    query_text: str,
    candidate_items: Iterable[dict[str, Any]],
    text_key: str = "text",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for item in candidate_items:
        enriched = dict(item)
        enriched["score"] = round(
            float(keyword_score(query_text, str(item.get(text_key, "")))), 4
        )
        scored.append(enriched)
    scored.sort(key=lambda v: v["score"], reverse=True)
    return scored[:top_k]


def rank_by_similarity(
    query_text: str,
    candidate_items: Iterable[dict[str, Any]],
    text_key: str = "text",
    top_k: int = 3,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    """
    Rank a small ad-hoc list of items against a query using OpenAI embeddings.

    Used by memory_store.py for memory items. Falls back to lexical ranking
    if the API key is unset (so unit tests / offline runs still work).

    Note: this does NOT cache embeddings. The previous version had a
    `cache_path` kwarg that was never actually read or written -- it has
    been removed.
    """
    items = list(candidate_items)
    if not items:
        return []

    texts = [str(item.get(text_key, "")).strip() for item in items]
    keep_indices = [i for i, t in enumerate(texts) if t]
    if not keep_indices:
        return []

    try:
        client = _build_openai_client()
    except RuntimeError:
        return lexical_rank(query_text, items, text_key=text_key, top_k=top_k)

    query_embedding = _embed_batch(client, [query_text], model)[0]
    item_embeddings = _embed_batch(client, [texts[i] for i in keep_indices], model)

    scored: list[dict[str, Any]] = []
    for idx, embedding in zip(keep_indices, item_embeddings):
        score = cosine_similarity(query_embedding, embedding)
        enriched = dict(items[idx])
        enriched["score"] = round(float(score), 4)
        scored.append(enriched)

    scored.sort(key=lambda v: v["score"], reverse=True)
    return scored[:top_k]
