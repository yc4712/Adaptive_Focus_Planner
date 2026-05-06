from ingestion.chunker import (
    ChunkingConfig,
    build_chunk_id,
    chunk_document,
    chunk_documents,
    chunk_text,
    is_low_value_chunk,
    repair_pdf_spacing,
    strip_front_matter,
    strip_reference_section,
    word_count,
)


# --- small helpers ----------------------------------------------------------

def test_word_count_basic():
    assert word_count("hello world") == 2
    assert word_count("") == 0
    assert word_count("a b c d e") == 5


def test_build_chunk_id_padding():
    assert build_chunk_id("paper", 0) == "paper_chunk_000"
    assert build_chunk_id("paper", 42) == "paper_chunk_042"


# --- preprocessing ----------------------------------------------------------

def test_repair_pdf_spacing_joins_hyphenated_linebreaks():
    text = "This is a hyphen-\nated word example."
    assert repair_pdf_spacing(text) == "This is a hyphenated word example."


def test_repair_pdf_spacing_collapses_runs():
    text = "lots   of    spaces\n\n\n\nand newlines"
    cleaned = repair_pdf_spacing(text)
    assert "  " not in cleaned
    assert "\n\n\n" not in cleaned


def test_strip_front_matter_starts_at_abstract():
    text = "Title\nAuthors\nAffiliation\n\nABSTRACT\nThis paper studies focus."
    cleaned = strip_front_matter(text)
    assert cleaned.lower().startswith("abstract")


def test_strip_front_matter_falls_back_to_introduction():
    text = "Title\nAuthors\n\n1. Introduction\nThis paper studies focus."
    cleaned = strip_front_matter(text)
    assert "Introduction" in cleaned


def test_strip_reference_section_cuts_trailing_refs():
    text = (
        "Main body of paper discussing breaks and focus.\n\n"
        "References\n"
        "Smith, J. (2020). Some paper.\n"
        "Jones, K. (2021). Another paper."
    )
    cleaned = strip_reference_section(text)
    assert "main body" in cleaned.lower()
    assert "smith" not in cleaned.lower()


# --- chunking ---------------------------------------------------------------

def test_chunk_text_produces_at_least_one_chunk_for_real_prose():
    text = (
        "ABSTRACT\n"
        "This study examines focus and breaks. We found that microbreaks "
        "improve subsequent performance across multiple task types and "
        "populations. Cognitive recovery during work has been studied "
        "extensively in organizational behavior. Short breaks help restore "
        "attention. The literature supports these findings strongly.\n\n"
        "Section two discusses methodology and design choices in detail. "
        "We recruited participants from a university subject pool and "
        "measured performance on a sustained attention task. The protocol "
        "lasted 90 minutes per session with breaks at fixed intervals."
    )
    cfg = ChunkingConfig(chunk_size=80, chunk_overlap_sentences=2, min_chunk_size=30)
    chunks = chunk_text(text, cfg)
    assert len(chunks) >= 1


def test_chunk_text_drops_pure_boilerplate():
    text = (
        "Journal homepage\n"
        "All rights reserved\n"
        "Corresponding author: jane@example.com\n"
        "doi.org/10.1234/abc\n"
        "12\n"
    )
    cfg = ChunkingConfig(chunk_size=80, chunk_overlap_sentences=2, min_chunk_size=30)
    assert chunk_text(text, cfg) == []


def test_chunk_text_strips_inline_citations():
    text = (
        "ABSTRACT\n"
        "Studies (Schultz et al., 2003; Wylie & Allport, 2000) show that "
        "breaks improve focus across many task types and populations [12]. "
        "Hunter and Wu (2016) reported similar findings in office workers. "
        "Cognitive recovery during work has been studied extensively. Short "
        "breaks help restore attention and reduce fatigue across tasks."
    )
    cfg = ChunkingConfig(chunk_size=200, chunk_overlap_sentences=2, min_chunk_size=30)
    chunks = chunk_text(text, cfg)
    combined = " ".join(chunks)
    assert "Schultz" not in combined
    assert "Wylie" not in combined
    assert "[12]" not in combined
    # narrative author names stay; just the year is dropped
    assert "Hunter and Wu" in combined
    assert "(2016)" not in combined


def test_chunk_document_returns_well_formed_records():
    doc = {
        "doc_id": "test_doc",
        "title": "Test Paper",
        "source": "articles",
        "path": "data/raw_knowledge/test.txt",
        "file_type": ".txt",
        "raw_text": (
            "ABSTRACT\n"
            "This paper studies focus and breaks in detail across several "
            "experiments. We measured participant performance and found "
            "consistent improvements after short rest periods compared to "
            "uninterrupted work in a sustained attention paradigm."
        ),
    }
    chunks = chunk_document(doc, ChunkingConfig(chunk_size=200, min_chunk_size=20))
    assert len(chunks) >= 1
    first = chunks[0]
    expected_keys = {
        "chunk_id", "doc_id", "chunk_index", "title", "source",
        "path", "file_type", "text", "word_count", "tags",
    }
    assert expected_keys.issubset(first.keys())
    assert first["doc_id"] == "test_doc"
    assert first["chunk_index"] == 0


def test_chunk_documents_handles_empty_list():
    assert chunk_documents([]) == []


# --- low-value chunk detection ----------------------------------------------

def test_is_low_value_chunk_flags_short():
    cfg = ChunkingConfig(min_chunk_size=80)
    assert is_low_value_chunk("a b c d e", cfg)


def test_is_low_value_chunk_passes_real_prose():
    cfg = ChunkingConfig(min_chunk_size=20)
    prose = (
        "Microbreaks of 30 seconds improve performance on subsequent tasks. "
        "Cognitive recovery during work has been documented extensively in "
        "the organizational behavior literature across many task types and "
        "participant populations over the past two decades of research."
    )
    assert not is_low_value_chunk(prose, cfg)
