"""
Document-grounded RAG retriever.

Pipeline:
  1. build a natural-language query from planner context
  2. embedding-search the chunk index
  3. drop chunks that slipped past the chunker's filters
  4. sanitize chunk text for prompt/UI display
  5. return shaped evidence
"""

from __future__ import annotations

import re
from typing import Any

from retrieval.embed_index import EmbeddingIndex
from utils.text_cleaning import (
    NOISY_LINE_REGEXES,
    NOISY_LINE_SUBSTRINGS,
    count_citation_signals,
    count_noisy_substring_hits,
    looks_tabular,
)

# Chunks shorter than this aren't useful as evidence even if they passed
# the chunker's earlier check (e.g. when min_chunk_size was lowered).
MIN_EVIDENCE_WORDS = 60

# How long a single sanitized chunk should be when rendered in the prompt/UI.
DEFAULT_MAX_EVIDENCE_CHARS = 900

# Inline patterns stripped from individual lines during sanitization.
INLINE_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://(?:dx\.)?doi\.org/\S+", re.IGNORECASE),
    re.compile(r"\bdoi\s*:\s*\S+", re.IGNORECASE),
    re.compile(r"\[[Cc]ross[Rr]ef\]|\[[Pp]ub[Mm]ed\]|\[[Gg]oogle [Ss]cholar\]"),
    re.compile(r"[†‡§¶©]+"),
)

# Whole-line patterns that mark a line for outright removal.
LINE_DROP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^https?://(?:dx\.)?doi\.org/\S+$", re.IGNORECASE),
    re.compile(r"^\bdoi\s*:\s*\S+$", re.IGNORECASE),
    re.compile(r"^all rights reserved$", re.IGNORECASE),
    re.compile(r"^journal homepage$", re.IGNORECASE),
    re.compile(r"^corresponding author", re.IGNORECASE),
    re.compile(r"^creative commons license", re.IGNORECASE),
    re.compile(r"^copyright", re.IGNORECASE),
    re.compile(r"^available online", re.IGNORECASE),
    re.compile(r"^received .* accepted", re.IGNORECASE),
)


# ---------------------------------------------------------------------------
# Free helpers
# ---------------------------------------------------------------------------

def sanitize_chunk_text(text: str, max_chars: int = DEFAULT_MAX_EVIDENCE_CHARS) -> str:
    """
    Clean a retrieved chunk for prompt/UI display.

    The chunker already removed most noise at index-build time. This is a
    second pass that handles things specific to display: long URLs, citation
    parentheticals, and a final length cap.
    """
    if not text:
        return ""

    cleaned_lines: list[str] = []
    for raw_line in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue

        if any(pattern.search(line) for pattern in LINE_DROP_PATTERNS):
            continue
        # rows of stats and footnote-marker chains are tabular junk
        if line.count("±") >= 2:
            continue
        if re.search(r"(?:\*\s*[†‡])+|(?:[†‡]\s*){2,}", line):
            continue
        if re.fullmatch(r"(?:\d+(?:\.\d+)?\s+){5,}\d+(?:\.\d+)?", line):
            continue

        for pattern in INLINE_NOISE_PATTERNS:
            line = pattern.sub("", line)

        line = re.sub(r"\s{2,}", " ", line).strip(" ,;.-")
        if line:
            cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # drop "(Smith et al., 2020)" style citation parentheticals
    cleaned = re.sub(r"\([^\)]*\b(?:19|20)\d{2}[a-z]?[^\)]*\)", "", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if max_chars and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."

    return cleaned


def is_low_quality_result(result: dict[str, Any]) -> bool:
    """
    Defensive filter for retrieval-time. The chunker already drops most
    junk, so this only catches leftovers (and reuses the same noise
    constants instead of redefining them).
    """
    text = str(result.get("text", ""))
    word_count = int(result.get("word_count", 0))

    if word_count < MIN_EVIDENCE_WORDS:
        return True

    lower = text.lower()
    if count_noisy_substring_hits(lower) >= 2:
        return True
    if count_citation_signals(lower) > 8:
        return True
    if lower.count("±") >= 4:
        return True
    if lower.count("†") + lower.count("‡") >= 3:
        return True
    if looks_tabular(text, min_lines=6, ratio=0.65):
        return True

    return False


# ---------------------------------------------------------------------------
# RAGRetriever
# ---------------------------------------------------------------------------

# Per-task term seeds. These should be vocabulary that actually appears in
# productivity / cognitive-fatigue research (the terms a paper would use,
# not generic phrases like "task type: coding"). Embedding similarity rewards
# lexical/conceptual overlap with the indexed chunks, so the query needs to
# *use* this vocabulary -- otherwise the similarity scores end up dominated
# by the meta-text scaffolding.
TASK_VOCABULARY: dict[str, str] = {
    "coding": (
        "deep work programming sustained concentration cognitive load "
        "context switching flow state"
    ),
    "writing": (
        "deep work writing sustained concentration cognitive load "
        "creative work flow state"
    ),
    "reading": (
        "sustained attention reading comprehension vigilance fatigue "
        "mental effort"
    ),
    "admin": (
        "task switching shallow work email administrative attention "
        "residue interruptions"
    ),
}

ENERGY_VOCABULARY: dict[str, str] = {
    "low": "fatigue cognitive depletion mental fatigue ego depletion recovery rest",
    "mid": "attention regulation focus maintenance moderate effort",
    "high": "deep work sustained concentration peak performance flow",
}

OUTCOME_VOCABULARY: dict[str, str] = {
    "interrupted": "interruptions resumption lag task switching attention recovery",
    "abandoned": "fatigue burnout disengagement mental exhaustion",
    "extended": "flow state sustained concentration prolonged focus",
    "completed": "task completion focus duration optimal break timing",
}


def _energy_bucket(energy: Any) -> str:
    try:
        e = int(energy)
    except (TypeError, ValueError):
        return "mid"
    if e <= 2:
        return "low"
    if e >= 4:
        return "high"
    return "mid"


# Fields the retriever expects from the planner-side context dict.
QUERY_FIELDS: tuple[tuple[str, str], ...] = (
    ("task_type", "task"),
    ("time_of_day", "time of day"),
    ("energy_level", "energy"),
    ("last_outcome", "outcome"),
)

DEFAULT_FALLBACK_QUERY = (
    "microbreaks attention restoration cognitive fatigue work recovery "
    "focus duration deep work productivity"
)


class RAGRetriever:
    """
    Document-grounded retriever for the RAG pipeline.

    Wraps EmbeddingIndex with planner-aware query building, evidence-shaping,
    and a small defensive filter.
    """

    def __init__(
        self,
        chunks_path: str = "data/processed/processed_chunks.json",
        embeddings_path: str = "data/processed/chunk_embeddings.json",
        model: str = "text-embedding-3-small",
    ) -> None:
        self.index = EmbeddingIndex(
            chunks_path=chunks_path,
            embeddings_path=embeddings_path,
            model=model,
        )

    # Kept as a static method for backward compatibility with callers that
    # use RAGRetriever.sanitize_chunk_text.
    sanitize_chunk_text = staticmethod(sanitize_chunk_text)
    is_low_quality_result = staticmethod(is_low_quality_result)

    # ----- query construction ----------------------------------------------

    def build_query(self, context: dict[str, Any]) -> str:
        """
        Build a natural-language retrieval query from planner context.

        The query has two parts:
        1. *Vocabulary seed* -- domain-specific terms that overlap with the
           corpus. This is what actually drives embedding similarity for a
           short context like (coding, morning, energy=4, completed).
        2. *Context tag* -- a short trailing description of the situation,
           kept concise so it doesn't dominate the embedding.
        """
        task = (context.get("task_type") or "").lower()
        outcome = (context.get("last_outcome") or "").lower()
        energy_bucket = _energy_bucket(context.get("energy_level"))

        vocab_parts: list[str] = [
            "microbreaks",
            "rest breaks",
            "focus duration",
            "attention restoration",
            "cognitive recovery",
        ]
        if task in TASK_VOCABULARY:
            vocab_parts.append(TASK_VOCABULARY[task])
        vocab_parts.append(ENERGY_VOCABULARY[energy_bucket])
        if outcome in OUTCOME_VOCABULARY:
            vocab_parts.append(OUTCOME_VOCABULARY[outcome])

        # Light context tag; "for X during Y" is enough for the embedding
        # space to bias toward the right cluster without overwhelming the
        # vocabulary signal.
        context_parts: list[str] = []
        for key, label in QUERY_FIELDS:
            value = context.get(key)
            if value not in (None, ""):
                context_parts.append(f"{label} {value}")
        context_tag = ("; " + ", ".join(context_parts)) if context_parts else ""

        difficulty = context.get("difficulty")
        if difficulty:
            context_tag = (
                f"{context_tag}; difficulty {difficulty}" if context_tag
                else f"; difficulty {difficulty}"
            )

        urgency = context.get("urgency")
        if urgency:
            context_tag = (
                f"{context_tag}; urgency {urgency}" if context_tag
                else f"; urgency {urgency}"
            )
            # High-urgency sessions benefit most from research on
            # task completion, sustained motivation, and goal pursuit.
            try:
                if int(urgency) >= 4:
                    vocab_parts.append(
                        "task completion goal pursuit deadline motivation "
                        "sustained effort"
                    )
            except (TypeError, ValueError):
                pass

        if not vocab_parts:
            return DEFAULT_FALLBACK_QUERY

        return " ".join(vocab_parts) + context_tag

    # ----- evidence shaping ------------------------------------------------

    @staticmethod
    def shape_evidence(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": item["chunk_id"],
                "doc_id": item["doc_id"],
                "title": item.get("title", ""),
                "source": item.get("source", ""),
                "path": item.get("path", ""),
                "text": sanitize_chunk_text(item.get("text", "")),
                "score": item.get("score", 0.0),
                "rank": item.get("rank", 0),
                "word_count": item.get("word_count", 0),
            }
            for item in results
        ]

    # ----- main entry points ----------------------------------------------

    def retrieve(
        self,
        context: dict[str, Any],
        top_k: int = 5,
        fetch_k: int = 12,
    ) -> list[dict[str, Any]]:
        """Returns the shaped final evidence."""
        return self.retrieve_with_debug(context, top_k=top_k, fetch_k=fetch_k)[
            "final_evidence"
        ]

    def retrieve_with_debug(
        self,
        context: dict[str, Any],
        top_k: int = 5,
        fetch_k: int = 12,
    ) -> dict[str, Any]:
        """
        Same as retrieve(), but also returns the query and the unfiltered
        intermediate results -- handy for the Gradio "Retrieved Evidence" tab.
        """
        query = self.build_query(context)
        raw_results = self.index.search(query=query, top_k=fetch_k)
        filtered = [r for r in raw_results if not is_low_quality_result(r)]
        final_evidence = self.shape_evidence(filtered[:top_k])

        return {
            "query": query,
            "raw_results": raw_results,
            "filtered_results": filtered,
            "final_evidence": final_evidence,
        }


# Re-exports kept for callers that import these from retriever directly.
__all__ = [
    "RAGRetriever",
    "sanitize_chunk_text",
    "is_low_quality_result",
    "NOISY_LINE_REGEXES",
    "NOISY_LINE_SUBSTRINGS",
]
