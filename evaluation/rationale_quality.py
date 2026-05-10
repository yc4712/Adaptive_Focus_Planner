"""
Automatic rationale-quality scoring.

The proposal's research question (a) asks whether grounding the planner
in retrieved heuristics improves *consistency* and *explanation
quality*. We can measure both automatically.

Three component scores per rationale (all 0-1):

  1. cite_rate -- does the rationale use the chunk_ids it was given?
     A grounded explanation should reference its sources.

  2. specificity -- does it mention concrete planning numbers
     (focus minutes, break minutes, energy levels, difficulty,
     task type, time of day)? A vague rationale ("this should help
     you focus") scores 0; one that cites "45-minute coding block
     because energy is 4/5" scores higher.

  3. grounding -- does the rationale's vocabulary overlap with the
     retrieved chunks' content? Catches LLM rationales that name a
     chunk_id but don't actually use the chunk's substance.

These don't replace human ratings (and aren't trying to), but they
let us compare planner variants quantitatively without burning rater
time on every change.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from statistics import pstdev
from typing import Any


SPECIFICITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("focus_minutes",     re.compile(r"\b\d{1,3}\s*(?:-min|min|minute)", re.IGNORECASE)),
    ("break_minutes",     re.compile(r"\b\d{1,3}\s*-?(?:min|minute)?\s*break", re.IGNORECASE)),
    ("energy_level",      re.compile(r"energy(?:\s+level)?\s*(?:of|=|:)?\s*\d", re.IGNORECASE)),
    ("difficulty",        re.compile(r"difficulty\s*(?:of|=|:)?\s*\d", re.IGNORECASE)),
    ("task_type",         re.compile(r"\b(?:coding|writing|reading|admin)\b", re.IGNORECASE)),
    ("time_of_day",       re.compile(r"\b(?:first|middle|late|night)\b", re.IGNORECASE)),
)

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "if", "to", "of", "in", "on",
    "for", "with", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "as", "at", "by",
    "from", "you", "your", "we", "our", "their", "they", "he", "she",
    "his", "her", "i", "me", "my", "us", "them", "him", "than", "then",
    "so", "do", "does", "did", "have", "has", "had", "will", "would",
    "should", "could", "can", "may", "might", "must", "shall",
    "more", "less", "much", "many", "some", "any", "no", "not", "only",
    "also", "very", "too", "just", "now", "here", "there", "when",
    "where", "while", "after", "before", "during", "since", "until",
    "because", "though", "although", "even", "such", "what", "which",
    "who", "whom", "how", "why", "between", "up", "down", "out", "off",
    "over", "under", "again", "further", "into", "about", "above",
    "below", "across", "through", "without", "within", "around", "near",
    "next", "previous", "block", "blocks", "session", "sessions",
    "plan", "minutes", "minute", "min", "mins", "user", "users",
})


@dataclass(frozen=True)
class RationaleScore:
    cite_rate: float
    specificity: float
    grounding: float

    @property
    def overall(self) -> float:
        """Equally-weighted mean of the three sub-scores."""
        return round((self.cite_rate + self.specificity + self.grounding) / 3, 4)


def _tokenize(text: str) -> set[str]:
    """Lowercase, split on non-letter, drop short and stopword tokens."""
    if not text:
        return set()
    tokens = re.split(r"[^a-zA-Z]+", text.lower())
    return {t for t in tokens if len(t) >= 4 and t not in STOPWORDS}


def cite_rate_score(rationale: str, used_evidence: list[str]) -> float:
    """Fraction of provided chunk_ids that the rationale text mentions.

    If no evidence was provided, returns 1.0 (vacuously satisfied).
    """
    if not used_evidence:
        return 1.0
    rationale_lower = rationale.lower()
    cited = sum(1 for cid in used_evidence if cid.lower() in rationale_lower)
    return round(cited / len(used_evidence), 4)


def specificity_score(rationale: str) -> float:
    """Fraction of specificity patterns matched."""
    if not rationale:
        return 0.0
    matched = sum(
        1 for _, pat in SPECIFICITY_PATTERNS if pat.search(rationale)
    )
    return round(matched / len(SPECIFICITY_PATTERNS), 4)


def grounding_score(
    rationale: str,
    retrieved_chunks: list[dict[str, Any]],
) -> float:
    """Vocabulary overlap between the rationale and retrieved chunks.

    Returns the fraction of the rationale's content tokens (after
    stopword removal) that also appear in the retrieved chunks.
    Clamped to [0, 1]. If no chunks were retrieved, returns 1.0
    (vacuously satisfied -- the LLM had nothing to ground in).
    """
    if not retrieved_chunks:
        return 1.0
    rationale_tokens = _tokenize(rationale)
    if not rationale_tokens:
        return 0.0
    chunk_tokens: set[str] = set()
    for chunk in retrieved_chunks:
        chunk_tokens |= _tokenize(chunk.get("text", ""))
    if not chunk_tokens:
        return 0.0
    overlap = rationale_tokens & chunk_tokens
    return round(len(overlap) / len(rationale_tokens), 4)


def score_rationale(
    rationale: str,
    used_evidence: list[str],
    retrieved_chunks: list[dict[str, Any]],
) -> RationaleScore:
    """Score a single rationale on all three axes."""
    return RationaleScore(
        cite_rate=cite_rate_score(rationale, used_evidence),
        specificity=specificity_score(rationale),
        grounding=grounding_score(rationale, retrieved_chunks),
    )


# -----------------------------------------------------------------------------
# Consistency metric
# -----------------------------------------------------------------------------

def consistency_from_recommendations(
    recommendations_per_run: list[list[int]],
) -> dict[str, float]:
    """Given multiple runs of the same planner on the same input,
    measure how stable the focus recommendations are.

    Each run is a list of per-block focus minutes. We measure:
    - max-min spread per block, averaged across blocks
    - standard deviation per block, averaged across blocks
    - exact-match rate (fraction of (block, run) pairs equal to the
      modal recommendation for that block)
    """
    if not recommendations_per_run or not recommendations_per_run[0]:
        return {"spread": 0.0, "stdev": 0.0, "modal_match_rate": 1.0}

    n_blocks = len(recommendations_per_run[0])
    spreads: list[int] = []
    stdevs: list[float] = []
    modal_matches = 0
    total = 0
    for b in range(n_blocks):
        values = [run[b] for run in recommendations_per_run if len(run) > b]
        if not values:
            continue
        spreads.append(max(values) - min(values))
        stdevs.append(pstdev(values) if len(values) >= 2 else 0.0)
        modal_value, _ = Counter(values).most_common(1)[0]
        modal_matches += sum(1 for v in values if v == modal_value)
        total += len(values)

    return {
        "spread": round(sum(spreads) / max(1, len(spreads)), 2),
        "stdev": round(sum(stdevs) / max(1, len(stdevs)), 2),
        "modal_match_rate": round(modal_matches / max(1, total), 4),
    }
