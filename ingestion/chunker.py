"""
Chunk academic text documents into retrieval-friendly pieces.

Pipeline per document:
  1. preprocess: normalize whitespace, drop PDF noise, optionally strip
     front-matter and references
  2. split into paragraphs
  3. break oversized paragraphs at sentence-ish boundaries
  4. greedily combine paragraphs into chunks of ~chunk_size words
     with chunk_overlap words of context carried forward
  5. drop chunks that are still too short or still too noisy
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from utils.text_cleaning import (
    count_citation_signals,
    count_noisy_substring_hits,
    is_bare_page_number,
    is_figure_caption,
    is_noisy_line,
    looks_tabular,
    strip_inline_citations,
    strip_inline_noise_chars,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 300            # target words per chunk
    chunk_overlap: int = 60          # words of overlap between chunks
    min_chunk_size: int = 80         # drop chunks shorter than this
    max_paragraph_words: int = 500   # split paragraphs larger than this
    drop_front_matter: bool = True
    drop_reference_section: bool = True


# ---------------------------------------------------------------------------
# Small string helpers
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    return len(text.split())


def build_chunk_id(doc_id: str, chunk_index: int) -> str:
    return f"{doc_id}_chunk_{chunk_index:03d}"


def take_last_words(text: str, n_words: int) -> str:
    if n_words <= 0:
        return ""
    return " ".join(text.split()[-n_words:])


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def repair_pdf_spacing(text: str) -> str:
    """
    PDF-extracted text has predictable spacing damage:
    - mixed line endings
    - runs of spaces/tabs
    - words broken across lines with hyphens ("focus-\\ning")

    This is the chunker's own pass because PDF damage isn't covered by the
    generic whitespace normalization in normalizers.py.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # join "exam-\nple" and "exam- ple"
    text = re.sub(r"(\w)\s*-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    return text.strip()


def clean_pdf_noise(text: str) -> str:
    """
    Remove journal/header/footer boilerplate line-by-line, conservatively.

    The actual patterns live in utils.text_cleaning so chunker and retriever
    share the same definition of "noise".
    """
    cleaned: list[str] = []

    for raw_line in text.split("\n"):
        line = raw_line.strip()

        if not line:
            cleaned.append("")
            continue
        if is_bare_page_number(line):
            continue
        if is_noisy_line(line):
            continue
        if is_figure_caption(line):
            continue

        line = strip_inline_noise_chars(line)
        if line:
            cleaned.append(line)

    text = "\n".join(cleaned)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def strip_front_matter(text: str) -> str:
    """
    Start the document near ABSTRACT or INTRODUCTION, dropping title-page
    metadata. Prefer ABSTRACT if present; else fall back to INTRODUCTION.
    """
    lower = text.lower()

    abstract_match = re.search(r"\babstract\b", lower)
    if abstract_match:
        return text[abstract_match.start():].strip()

    intro_patterns = (r"\b1\.\s*introduction\b", r"\bintroduction\b")
    intro_positions = [
        m.start() for m in (re.search(p, lower) for p in intro_patterns) if m
    ]
    if intro_positions:
        return text[min(intro_positions):].strip()

    return text


def strip_reference_section(text: str) -> str:
    """
    Cut off the trailing references / bibliography block.
    """
    cut_patterns = (
        r"\nreferences\s*\n",
        r"\nreference\s*\n",
        r"\nbibliography\s*\n",
        r"\nworks cited\s*\n",
        r"\nliterature cited\s*\n",
    )

    lower = text.lower()
    cut_positions = [
        m.start() for m in (re.search(p, lower) for p in cut_patterns) if m
    ]
    if not cut_positions:
        return text
    return text[: min(cut_positions)].strip()


def preprocess_for_chunking(text: str, config: ChunkingConfig) -> str:
    text = repair_pdf_spacing(text)
    text = clean_pdf_noise(text)
    text = strip_inline_citations(text)
    if config.drop_front_matter:
        text = strip_front_matter(text)
    if config.drop_reference_section:
        text = strip_reference_section(text)
    return text.strip()


# ---------------------------------------------------------------------------
# Paragraph + chunk splitting
# ---------------------------------------------------------------------------

def split_into_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_large_paragraph(paragraph: str, max_words: int) -> list[str]:
    """
    If a paragraph is bigger than `max_words`:
    - try to split at sentence boundaries
    - fall back to fixed-size word windows when there's no punctuation
    """
    if word_count(paragraph) <= max_words:
        return [paragraph]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]

    # No usable sentence boundaries -> word windows.
    if len(sentences) <= 1:
        words = paragraph.split()
        return [
            " ".join(words[i : i + max_words]).strip()
            for i in range(0, len(words), max_words)
            if words[i : i + max_words]
        ]

    pieces: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = word_count(sent)
        if current and current_words + sent_words > max_words:
            pieces.append(" ".join(current).strip())
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        pieces.append(" ".join(current).strip())

    return [p for p in pieces if p]


def prepare_paragraphs(text: str, config: ChunkingConfig) -> list[str]:
    """Build paragraph-sized units, none larger than ~chunk_size words."""
    max_unit_words = min(config.max_paragraph_words, config.chunk_size)
    units: list[str] = []
    for paragraph in split_into_paragraphs(text):
        units.extend(split_large_paragraph(paragraph, max_unit_words))
    return units


def is_low_value_chunk(text: str, config: ChunkingConfig) -> bool:
    """
    Decide whether a finished chunk should be discarded.

    A chunk is low-value if it's too short, dominated by boilerplate,
    looks like a citation list, or looks like a stats table.
    """
    if word_count(text) < config.min_chunk_size:
        return True

    lower = text.lower()

    if count_noisy_substring_hits(lower) >= 2:
        return True
    if count_citation_signals(lower) >= 10:
        return True
    if lower.count("±") >= 4:
        return True
    if lower.count("†") + lower.count("‡") >= 3:
        return True
    if looks_tabular(text, min_lines=8, ratio=0.6):
        return True

    return False


def chunk_text(text: str, config: ChunkingConfig) -> list[str]:
    """Greedy chunking: pack paragraphs up to chunk_size, carry overlap forward."""
    text = preprocess_for_chunking(text, config)
    paragraphs = prepare_paragraphs(text, config)

    if not paragraphs:
        stripped = text.strip()
        if stripped and not is_low_value_chunk(stripped, config):
            return [stripped]
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for paragraph in paragraphs:
        p_words = word_count(paragraph)
        would_overflow = current_parts and current_words + p_words > config.chunk_size

        if would_overflow:
            chunk = "\n\n".join(current_parts).strip()
            if not is_low_value_chunk(chunk, config):
                chunks.append(chunk)

            overlap_text = take_last_words(chunk, config.chunk_overlap)
            current_parts = [overlap_text, paragraph] if overlap_text else [paragraph]
            current_words = word_count(" ".join(current_parts))
        else:
            current_parts.append(paragraph)
            current_words += p_words

    if current_parts:
        chunk = "\n\n".join(current_parts).strip()
        if not is_low_value_chunk(chunk, config):
            chunks.append(chunk)

    return chunks


# ---------------------------------------------------------------------------
# Document-level entry points
# ---------------------------------------------------------------------------

def chunk_document(
    doc: dict[str, Any],
    config: ChunkingConfig | None = None,
) -> list[dict[str, Any]]:
    resolved_config = config or ChunkingConfig()

    doc_id = str(doc["doc_id"])
    text = str(doc.get("normalized_text") or doc.get("raw_text") or "").strip()
    if not text:
        return []

    return [
        {
            "chunk_id": build_chunk_id(doc_id, idx),
            "doc_id": doc_id,
            "chunk_index": idx,
            "title": str(doc.get("title", "")),
            "source": str(doc.get("source", "articles")),
            "path": str(doc.get("path", "")),
            "file_type": str(doc.get("file_type", "")),
            "text": chunk,
            "word_count": word_count(chunk),
            "tags": doc.get("tags", []),
        }
        for idx, chunk in enumerate(chunk_text(text, resolved_config))
    ]


def chunk_documents(
    docs: list[dict[str, Any]],
    config: ChunkingConfig | None = None,
) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, config=config))
    return all_chunks
