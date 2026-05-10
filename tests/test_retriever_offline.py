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
        {"task_type": "coding", "time_of_day": "first", "energy_level": 4}
    )
    # context tag preserved
    assert "coding" in query
    assert "first" in query


def test_build_query_injects_task_vocabulary():
    """Embedding similarity is driven by lexical overlap with the corpus,
    so the query must inject task-specific vocabulary."""
    retriever = RAGRetriever()
    coding_query = retriever.build_query({"task_type": "coding", "energy_level": 4})
    assert "deep work" in coding_query.lower()

    reading_query = retriever.build_query({"task_type": "reading", "energy_level": 2})
    assert "vigilance" in reading_query.lower() or "comprehension" in reading_query.lower()


def test_build_query_low_energy_adds_recovery_terms():
    retriever = RAGRetriever()
    query = retriever.build_query({"task_type": "writing", "energy_level": 1})
    assert "fatigue" in query.lower() or "recovery" in query.lower() or "depletion" in query.lower()


def test_build_query_outcome_specific_terms():
    retriever = RAGRetriever()
    interrupted_query = retriever.build_query(
        {"task_type": "coding", "last_outcome": "interrupted"}
    )
    assert "interruption" in interrupted_query.lower() or "switching" in interrupted_query.lower()


def test_build_query_includes_urgency_in_context_tag():
    retriever = RAGRetriever()
    query = retriever.build_query(
        {"task_type": "coding", "energy_level": 4, "urgency": 5}
    )
    assert "urgency" in query.lower()


def test_build_query_high_urgency_adds_completion_vocabulary():
    """High-urgency contexts should pull on task-completion / motivation
    research, not just on focus-duration research."""
    retriever = RAGRetriever()
    high_urgency = retriever.build_query(
        {"task_type": "coding", "energy_level": 4, "urgency": 5}
    )
    assert "completion" in high_urgency.lower() or "motivation" in high_urgency.lower()
    # And the same query without urgency does NOT have those terms
    no_urgency = retriever.build_query({"task_type": "coding", "energy_level": 4})
    assert "task completion" not in no_urgency.lower()


def test_build_query_falls_back_with_empty_context():
    retriever = RAGRetriever()
    query = retriever.build_query({})
    # The default still contains domain vocabulary even with no context.
    assert "microbreak" in query.lower() or "fatigue" in query.lower()
