from __future__ import annotations

from pathlib import Path
from typing import Any

SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md"}


def make_doc_id(path: Path) -> str:
    """
    Create a stable document ID from a filename.
    Example:
        'Deep Work Notes.txt' -> 'deep_work_notes'
    """
    doc_id = path.stem.lower().strip()
    doc_id = doc_id.replace(" ", "_").replace("-", "_")
    return doc_id


def infer_title(path: Path) -> str:
    """
    Use the filename stem as the default title.
    Example:
        'deep_work_notes.txt' -> 'deep_work_notes'
    """
    return path.stem.strip()


def load_text_file(path: str | Path, source: str = "articles") -> dict[str, Any]:
    """
    Load a single text or markdown file and return a standardized document dict.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_TEXT_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {path.suffix}. "
            f"Supported types: {sorted(SUPPORTED_TEXT_EXTENSIONS)}"
        )

    raw_text = path.read_text(encoding="utf-8").strip()

    return {
        "doc_id": make_doc_id(path),
        "title": infer_title(path),
        "source": source,
        "path": str(path),
        "file_type": path.suffix.lower(),
        "raw_text": raw_text,
    }


def load_documents(
    data_dir: str | Path = "data/raw_knowledge",
    source: str = "articles",
) -> list[dict[str, Any]]:
    """
    Load all supported text files from a directory into a list of document dicts.
    """
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    documents: list[dict[str, Any]] = []

    for path in sorted(data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS:
            doc = load_text_file(path, source=source)
            documents.append(doc)

    return documents


def preview_documents(documents: list[dict[str, Any]], preview_chars: int = 120) -> None:
    """
    Print a quick preview of loaded documents for debugging.
    """
    print(f"Loaded {len(documents)} documents")

    for doc in documents:
        preview = doc["raw_text"][:preview_chars].replace("\n", " ")
        print("-" * 60)
        print(f"doc_id:    {doc['doc_id']}")
        print(f"title:     {doc['title']}")
        print(f"path:      {doc['path']}")
        print(f"file_type: {doc['file_type']}")
        print(f"chars:     {len(doc['raw_text'])}")
        print(f"preview:   {preview}")


if __name__ == "__main__":
    docs = load_documents("data/raw_knowledge", source="articles")
    preview_documents(docs)