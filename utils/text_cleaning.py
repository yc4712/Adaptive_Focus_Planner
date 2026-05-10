"""
Shared text-cleaning utilities for academic PDF text.

Used in two places:
- ingestion/chunker.py: cleans text before chunking and decides whether
  a finished chunk is too noisy to keep
- retrieval/retriever.py: sanitizes retrieved chunk text before it goes
  into LLM prompts or the UI

Centralizing the patterns here is the whole point: there used to be
three copies of these substrings/regexes drifting out of sync.

The functions split into two layers:

  Line-level: classify or rewrite individual lines (header/footer
  boilerplate, page numbers, figure-caption lines).

  Inline: strip patterns that appear *inside* otherwise-good prose --
  in-text citations like `(Smith et al., 2020)` or `[12]`, running
  author headers like `BIWER et al .`, and so on. Inline cleaning is
  what makes the difference for retrieval quality, because these
  patterns survived the original line-level filter and went straight
  into the embeddings.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Line-level pattern sets
# ---------------------------------------------------------------------------

# Substrings that, if present anywhere in a single line, mean the line is
# almost certainly journal/header/footer boilerplate.
NOISY_LINE_SUBSTRINGS: tuple[str, ...] = (
    "all rights reserved",
    "available online",
    "contents lists available at sciencedirect",
    "journal homepage",
    "corresponding author",
    "e-mail addresses:",
    "email addresses:",
    "downloaded from",
    "terms and conditions",
    "creative commons license",
    "creative commons attribution",
    "this is an open access article",
    "this article is intended solely for the personal use",
    "this document is copyrighted by",
    "wiley online library",
    "plos one | https://doi.org",
    "https://doi.org/",
    "doi.org/",
    "[crossref]",
    "[pubmed]",
    "[google scholar]",
    "continued on next page",
    "data availability statement",
    "competing interests",
    "competing interest",
    "funding:",
    "received funding",
    "supported by a grant",
    "no competing interests",
    "permits unrestricted",
    "the authors have declared",
    "supporting information",
    "prisma flow diagram",
)

# Whole-line labels (compared against `line.lower()` exactly).
NOISY_LINE_LABELS: frozenset[str] = frozenset(
    {"article info", "keywords:", "keywords"}
)

# Regex patterns that match noisy lines.
NOISY_LINE_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"received .*accepted", re.IGNORECASE),
    re.compile(r"journal of [a-z].*\(\d{4}\)", re.IGNORECASE),
    re.compile(r"\bdoi\s*:\s*\S+", re.IGNORECASE),
    re.compile(r"\btable\s+\d+\b", re.IGNORECASE),
    # row of 3+ floats (table rows)
    re.compile(r"^\d+(\.\d+)?\s+\d+(\.\d+)?\s+\d+(\.\d+)?"),
    # marker chains like "* † ‡ †"
    re.compile(r"(?:\*\s*[†‡])+|(?:[†‡]\s*){2,}"),
    # date-and-page footers like "August 31, 2022 9 / 27"
    re.compile(
        r"^(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},?\s+\d{4}\s+\d+\s*/\s*\d+",
        re.IGNORECASE,
    ),
    # "Vol. 12, No. 3" style markers
    re.compile(r"^\s*vol\.\s*\d+,?\s*no\.\s*\d+", re.IGNORECASE),
    # PDF horizontal rule artifacts: long runs of dashes (table separators)
    re.compile(r"^\s*[-=_]{10,}\s*$"),
)

# Lines that look like figure/table captions. These often get injected
# mid-paragraph by PDF extractors and break the prose.
FIGURE_CAPTION_REGEX = re.compile(
    r"^\s*(?:fig(?:ure)?|tab(?:le)?)\.?\s*\d+\b",
    re.IGNORECASE,
)

# Substrings that hint a chunk is a citation/reference list.
CITATION_LIKE_SIGNALS: tuple[str, ...] = ("et al.", "(20", "(19", " doi:", "doi.org")

# Symbols stripped after a line passes the filters.
INLINE_NOISE_CHARS_REGEX = re.compile(r"[†‡§¶©]")


# ---------------------------------------------------------------------------
# Inline (within-line) citation patterns
# ---------------------------------------------------------------------------
#
# These run AFTER line-level filtering and clean noise that survives inside
# otherwise-good prose. Order matters: paren citations get stripped before
# the trailing-year pattern, so we don't accidentally double-strip.
#

# "(Smith et al., 2020)", "(Smith, 2020)", "(Smith & Jones, 2020)",
# "(Smith, 2020; Jones, 2021)" — anything in parens with a 4-digit year inside.
PAREN_CITATION_REGEX = re.compile(r"\(\s*[^)]*\b(?:19|20)\d{2}[a-z]?[^)]*\)")

# "[12]", "[12, 13]", "[1-5]", "[1; 2]", "[5, p. 34]" — numeric reference
# markers, including the form with a page number suffix and possibly a
# newline inside (PDF extraction puts a wrap mid-citation).
BRACKET_REF_REGEX = re.compile(
    r"\[\s*\d+(?:\s*[,\-;–]\s*(?:p+\.?\s*)?\d+)*\s*\]",
    re.DOTALL,
)

# "Smith (2020)", "Smith and Jones (2020)", "Smith et al. (2020)" — author
# name(s) followed by a year in parens. Strip just the "(2020)" so the
# author's name in the prose remains readable.
NARRATIVE_YEAR_REGEX = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?(?:\s+et\s+al\.?)?)\s*\(\s*(?:19|20)\d{2}[a-z]?\s*\)"
)

# All-caps surname running-page headers like "BIWER et al ." — a journal
# template artifact. Always at least two characters of all-caps before
# "et al" to avoid matching legitimate prose.
RUNNING_HEADER_REGEX = re.compile(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\s+et\s+al\.?\s*", re.UNICODE)


# ---------------------------------------------------------------------------
# Line-level helpers
# ---------------------------------------------------------------------------

def is_noisy_line(line: str) -> bool:
    """Return True if a single line is PDF boilerplate we should drop."""
    if not line:
        return False

    lower = line.lower()
    if lower in NOISY_LINE_LABELS:
        return True
    if any(marker in lower for marker in NOISY_LINE_SUBSTRINGS):
        return True
    if any(rx.search(line) for rx in NOISY_LINE_REGEXES):
        return True
    if line.count("±") >= 2:
        return True
    return False


def is_bare_page_number(line: str) -> bool:
    """Standalone 1-3 digit lines are almost always page numbers."""
    return bool(re.fullmatch(r"\d{1,3}", line))


def is_figure_caption(line: str) -> bool:
    """Lines starting with 'Figure 1', 'Fig. 2', 'Table 3', etc."""
    return bool(FIGURE_CAPTION_REGEX.match(line))


def strip_inline_noise_chars(line: str) -> str:
    """Remove leftover marker symbols that survived line-level filtering."""
    return INLINE_NOISE_CHARS_REGEX.sub("", line).strip()


# ---------------------------------------------------------------------------
# Inline citation cleaning
# ---------------------------------------------------------------------------

def strip_inline_citations(text: str) -> str:
    """
    Remove in-text citations and other PDF-extraction debris from prose
    without removing the surrounding text.

    Handles:
    - "(Smith et al., 2020)" / "(Smith, 2020; Jones, 2021)"  -> ""
    - "[12]" / "[1, 2, 3]" / "[1-5]" / "[5, p. 34]"          -> ""
    - "Smith (2020)" / "Smith et al. (2020)"                  -> "Smith"
                                                              ("Smith et al.")
    - "BIWER et al ." (running header, all-caps)              -> ""
    - "et al ." with awkward spacing                          -> "et al."
    - mid-paragraph URLs and DOIs (including pypdf-fragmented forms
      like "https://do i.org/10.137 1/journal")               -> ""
    - mid-paragraph journal banners ("PLOS ONE | ...")        -> ""

    Then collapses the leftover whitespace and stray punctuation.
    """
    if not text:
        return text

    # First, the broken-URL form pypdf produces. Match a URL that may have
    # spaces inserted inside it (column-extraction artifact). The continuation
    # groups after the first whitespace are restricted to fragments that
    # *look* URL-ish (contain a slash, dot, or hyphen) so we don't eat real
    # prose words that happen to follow a URL.
    text = re.sub(
        r"https?://[\w./\-]+(?:\s+[\w./\-]*[./\-][\w./\-]*){0,8}",
        "",
        text,
    )
    # Same idea for inline DOIs without the http prefix.
    text = re.sub(
        r"\bdoi\.org/[\w./\-]+(?:\s+[\w./\-]*[./\-][\w./\-]*){0,6}",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Mid-paragraph journal banners produced when a footer slipped in.
    text = re.sub(
        r"\bPLOS ONE\b\s*\|?\s*[A-Za-z .]*",
        "",
        text,
    )

    # Long runs of dashes (horizontal-rule artifacts) -- these creep in when
    # pypdf flattens a table separator into prose.
    text = re.sub(r"[-=_]{5,}", " ", text)

    # Citations.
    text = PAREN_CITATION_REGEX.sub("", text)
    text = BRACKET_REF_REGEX.sub("", text)
    text = RUNNING_HEADER_REGEX.sub("", text)

    # Strip just the "(YEAR)" part of "Author (YEAR)" so the author name
    # remains in the sentence.
    def _strip_year(match: re.Match[str]) -> str:
        whole = match.group(0)
        return re.sub(r"\s*\(\s*(?:19|20)\d{2}[a-z]?\s*\)", "", whole).rstrip()

    text = NARRATIVE_YEAR_REGEX.sub(_strip_year, text)

    # Normalize the lower-case "et al ." form (extracted with stray space).
    text = re.sub(r"\bet\s+al\s+\.", "et al.", text)

    # Tidy spacing/punctuation left behind by stripping.
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\(\s*[,;]\s*", "(", text)
    text = re.sub(r"\s*,\s*\)", ")", text)
    text = re.sub(r"\(\s*\)", "", text)
    # leading orphan punctuation that gets exposed when a citation at the
    # start of a sentence is stripped
    text = re.sub(r"(^|\n)\s*[,.;:]\s*", r"\1", text)
    # collapse doubled periods/commas that result from stripping a [N].
    # right after an existing period (e.g. "Bennett et al. [17]." -> "et al..")
    text = re.sub(r"\.\.+", ".", text)
    text = re.sub(r",,+", ",", text)
    # collapse runs of horizontal whitespace but PRESERVE newlines, since
    # downstream chunking uses them to detect section/paragraph boundaries.
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Chunk-level helpers (for whole multi-line blocks of text)
# ---------------------------------------------------------------------------

def count_noisy_substring_hits(text_lower: str) -> int:
    return sum(1 for marker in NOISY_LINE_SUBSTRINGS if marker in text_lower)


def count_citation_signals(text_lower: str) -> int:
    return sum(text_lower.count(sig) for sig in CITATION_LIKE_SIGNALS)


def looks_tabular(text: str, min_lines: int = 6, ratio: float = 0.65) -> bool:
    """
    Heuristic: a chunk that is mostly short numeric-looking lines is probably
    a table or a stat dump and isn't useful for prose retrieval.
    """
    nonempty_lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(nonempty_lines) < min_lines:
        return False

    numericish = sum(
        1
        for line in nonempty_lines
        if re.search(r"\d", line) and len(line.split()) <= 14
    )
    return numericish >= max(4, int(len(nonempty_lines) * ratio))
