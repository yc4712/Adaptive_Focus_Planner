from retrieval.retriever import (
    RAGRetriever,
    is_low_quality_result,
    sanitize_chunk_text,
)


def test_sanitize_chunk_text_strips_doi_url():
    text = "Some prose. https://doi.org/10.1234/abc rest of paragraph."
    cleaned = sanitize_chunk_text(text, max_chars=0)
    assert "doi.org" not in cleaned
    assert "Some prose" in cleaned


def test_sanitize_chunk_text_strips_year_parens():
    text = "The breaks (Smith et al., 2020) help."
    cleaned = sanitize_chunk_text(text, max_chars=0)
    assert "Smith" not in cleaned


def test_sanitize_chunk_text_drops_doi_only_lines():
    text = "Useful prose about focus.\nhttps://doi.org/10.1234/xyz\nMore prose."
    cleaned = sanitize_chunk_text(text, max_chars=0)
    assert "doi.org" not in cleaned


def test_sanitize_chunk_text_truncates():
    text = "word " * 500
    cleaned = sanitize_chunk_text(text, max_chars=200)
    assert len(cleaned) <= 210  # allows space for the trailing "..."
    assert cleaned.endswith("...")


def test_is_low_quality_result_flags_short():
    assert is_low_quality_result({"text": "ok", "word_count": 10})


def test_is_low_quality_result_passes_long_clean():
    assert not is_low_quality_result(
        {"text": "real prose " * 80, "word_count": 160}
    )


def test_is_low_quality_result_flags_boilerplate():
    junk = (
        "Journal homepage. All rights reserved. Corresponding author: "
        "x@y.com. " + "filler " * 100
    )
    assert is_low_quality_result({"text": junk, "word_count": 200})


def test_build_query_uses_provided_context():
    retriever = RAGRetriever()
    query = retriever.build_query(
        {"task_type": "coding", "time_of_day": "morning", "energy_level": 4}
    )
    assert "coding" in query
    assert "morning" in query


def test_build_query_falls_back_with_empty_context():
    retriever = RAGRetriever()
    query = retriever.build_query({})
    assert "focus" in query.lower() or "productivity" in query.lower()
