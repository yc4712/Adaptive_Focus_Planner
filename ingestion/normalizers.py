from __future__ import annotations

import re
from typing import Any


def normalize_whitespace(text: str) -> str:
    """
    Clean common spacing issues while preserving paragraph breaks.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")  # non-breaking space
    text = text.replace("\t", " ")

    # Remove trailing spaces on lines
    text = "\n".join(line.rstrip() for line in text.split("\n"))

    # Collapse multiple spaces
    text = re.sub(r"[ ]{2,}", " ", text)

    # Collapse 3+ newlines into 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_document(doc: dict[str, Any]) -> dict[str, Any]:
    """
    Return a copy of the document with normalized_text added.
    """
    normalized_doc = dict(doc)
    raw_text = str(doc.get("raw_text", ""))
    normalized_doc["normalized_text"] = normalize_whitespace(raw_text)
    return normalized_doc


def normalize_documents(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Normalize a list of documents.
    """
    return [normalize_document(doc) for doc in docs]