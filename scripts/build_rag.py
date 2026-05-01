"""
End-to-end RAG pipeline.

Run from the project root:

    python -m scripts.build_rag                  # build everything
    python -m scripts.build_rag --skip-pdfs      # PDFs already converted
    python -m scripts.build_rag --skip-embed     # only build chunks
    python -m scripts.build_rag --force          # rebuild embeddings
                                                 # even if cache exists

The three stages:
  1. PDF -> .txt    (skipped automatically if there are no .pdf files
                     in the input dir)
  2. .txt -> chunks (`processed_chunks.json`)
  3. chunks -> embeddings (`chunk_embeddings.json`)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ingestion.build_corpus import build_corpus
from ingestion.chunker import ChunkingConfig
from ingestion.pdf_to_txt import convert_pdf_folder_to_txt
from retrieval.embed_index import EmbeddingIndex

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw_knowledge"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_PATH = PROCESSED_DIR / "processed_chunks.json"
EMBEDDINGS_PATH = PROCESSED_DIR / "chunk_embeddings.json"
EMBEDDING_MODEL = "text-embedding-3-small"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_DIR,
        help=f"Directory holding source PDFs/txts (default: {RAW_DIR})",
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=CHUNKS_PATH,
        help=f"Where to write processed chunks (default: {CHUNKS_PATH})",
    )
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=EMBEDDINGS_PATH,
        help=f"Where to write embeddings cache (default: {EMBEDDINGS_PATH})",
    )
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    parser.add_argument("--skip-pdfs", action="store_true")
    parser.add_argument("--skip-embed", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild embeddings even if cache exists")
    return parser.parse_args(argv)


def stage_pdfs_to_txt(input_dir: Path) -> int:
    if not input_dir.exists():
        print(f"[1/3] Input directory not found: {input_dir}", file=sys.stderr)
        return 0

    pdfs = list(input_dir.glob("*.pdf"))
    if not pdfs:
        print(f"[1/3] No PDFs in {input_dir}, skipping conversion.")
        return 0

    print(f"[1/3] Converting {len(pdfs)} PDFs in {input_dir} ...")
    written = convert_pdf_folder_to_txt(input_dir, input_dir)
    print(f"      wrote {len(written)} .txt files")
    return len(written)


def stage_build_chunks(input_dir: Path, chunks_path: Path) -> int:
    print(f"[2/3] Chunking {input_dir} -> {chunks_path}")
    config = ChunkingConfig(
        chunk_size=300,
        chunk_overlap=60,
        min_chunk_size=80,
        max_paragraph_words=300,
        drop_front_matter=True,
        drop_reference_section=True,
    )
    chunks = build_corpus(
        input_dir=input_dir,
        output_path=chunks_path,
        chunk_config=config,
    )
    return len(chunks)


def stage_build_embeddings(
    chunks_path: Path,
    embeddings_path: Path,
    model: str,
    force: bool,
) -> None:
    print(f"[3/3] Building embeddings ({model}) -> {embeddings_path}")
    index = EmbeddingIndex(
        chunks_path=chunks_path,
        embeddings_path=embeddings_path,
        model=model,
    )
    index.build_index(force_rebuild=force)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.skip_pdfs:
        stage_pdfs_to_txt(args.input_dir)
    else:
        print("[1/3] Skipping PDF conversion (--skip-pdfs)")

    n_chunks = stage_build_chunks(args.input_dir, args.chunks_path)
    if n_chunks == 0:
        print("No chunks produced -- aborting before embeddings.", file=sys.stderr)
        return 1

    if args.skip_embed:
        print("[3/3] Skipping embeddings (--skip-embed)")
    else:
        stage_build_embeddings(
            args.chunks_path, args.embeddings_path, args.model, args.force
        )

    print("\nPipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
