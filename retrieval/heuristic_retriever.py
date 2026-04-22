from __future__ import annotations

from pathlib import Path
from typing import Any

from retrieval.embed_index import rank_by_similarity
from utils.io import load_json


def load_knowledge_corpus(corpus_path: Path) -> list[dict[str, Any]]:
    data = load_json(corpus_path, default=[])

    if not isinstance(data, list):
        raise ValueError("knowledge_corpus.json must contain a list of items.")

    cleaned: list[dict[str, Any]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue

        text = str(item.get("text", "")).strip()
        source = str(item.get("source", "unknown")).strip()
        tags = item.get("tags", [])

        if not text:
            continue

        if not isinstance(tags, list):
            tags = []

        cleaned.append(
            {
                "id": item.get("id", f"kb_{i}"),
                "text": text,
                "source": source,
                "tags": [str(tag).strip() for tag in tags],
            }
        )

    return cleaned


def build_retrieval_query(
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
) -> str:
    return (
        f"task_type={task_type}; "
        f"time_of_day={time_of_day}; "
        f"energy={energy}; "
        f"last_outcome={last_outcome}"
    )


def build_knowledge_items(corpus: list[dict[str, Any]]) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for item in corpus:
        tags = ", ".join(item.get("tags", []))
        text = (
            f"source={item.get('source', 'unknown')}; "
            f"tags={tags}; "
            f"text={item['text']}"
        )
        items.append(
            {
                "id": str(item["id"]),
                "text": text,
                "raw_text": item["text"],
                "source": str(item.get("source", "unknown")),
            }
        )
    return items


def retrieve_knowledge(
    corpus_path: Path,
    task_type: str,
    time_of_day: str,
    energy: int,
    last_outcome: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    corpus = load_knowledge_corpus(corpus_path)
    knowledge_items = build_knowledge_items(corpus)
    query = build_retrieval_query(
        task_type=task_type,
        time_of_day=time_of_day,
        energy=energy,
        last_outcome=last_outcome,
    )

    ranked = rank_by_similarity(
        query_text=query,
        candidate_items=knowledge_items,
        top_k=top_k,
    )

    results: list[dict[str, Any]] = []
    for item in ranked:
        results.append(
            {
                "id": item["id"],
                "text": item.get("raw_text", item["text"]),
                "source": item.get("source", "unknown"),
                "score": item["score"],
            }
        )
    return results