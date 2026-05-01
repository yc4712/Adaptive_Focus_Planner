"""
End-to-end corpus build: load raw text -> normalize -> chunk -> save.
Run as `python -m ingestion.build_corpus`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ingestion.chunker import ChunkingConfig, chunk_documents
from ingestion.loaders import load_documents
from ingestion.normalizers import normalize_documents
from utils.io import save_json


def build_corpus(
    input_dir: str | Path = "data/raw_knowledge",
    output_path: str | Path = "data/processed/processed_chunks.json",
    source: str = "articles",
    chunk_config: ChunkingConfig | None = None,
) -> list[dict[str, Any]]:
    config = chunk_config or ChunkingConfig()

    docs = load_documents(input_dir, source=source)
    normalized_docs = normalize_documents(docs)
    chunks = chunk_documents(normalized_docs, config=config)

    save_json(Path(output_path), chunks)

    avg_words = (
        sum(c["word_count"] for c in chunks) / len(chunks) if chunks else 0.0
    )
    print(
        f"Build complete\n"
        f"  Loaded documents:    {len(docs)}\n"
        f"  Normalized docs:     {len(normalized_docs)}\n"
        f"  Total chunks:        {len(chunks)}\n"
        f"  Average chunk words: {avg_words:.1f}\n"
        f"  Saved to:            {output_path}"
    )
    return chunks


if __name__ == "__main__":
    config = ChunkingConfig(
        chunk_size=300,
        chunk_overlap=60,
        min_chunk_size=80,
        max_paragraph_words=300,
        drop_front_matter=True,
        drop_reference_section=True,
    )
    build_corpus(chunk_config=config)
