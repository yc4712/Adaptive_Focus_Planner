from utils.text_cleaning import (
    count_citation_signals,
    count_noisy_substring_hits,
    is_bare_page_number,
    is_figure_caption,
    is_noisy_line,
    looks_tabular,
    strip_inline_citations,
)

# --- noisy-line classifier ---------------------------------------------------

def test_is_noisy_line_flags_journal_boilerplate():
    assert is_noisy_line("Journal homepage")
    assert is_noisy_line("All rights reserved")
    assert is_noisy_line("Corresponding author: jane@example.com")


def test_is_noisy_line_passes_normal_prose():
    assert not is_noisy_line("This is a normal sentence about breaks.")
    assert not is_noisy_line("Pomodoro is a productivity technique.")


def test_is_bare_page_number():
    assert is_bare_page_number("12")
    assert is_bare_page_number("3")
    assert not is_bare_page_number("page 12")
    assert not is_bare_page_number("12 minutes")


def test_is_figure_caption():
    assert is_figure_caption("Figure 1. Study procedure.")
    assert is_figure_caption("Fig. 2 Results overview")
    assert is_figure_caption("Table 3: Group means")
    assert not is_figure_caption("the figure shows that")


# --- inline citation stripping -----------------------------------------------

def test_strip_paren_citation_with_year():
    text = "Studies show benefits (Schultz et al., 2003) for breaks."
    assert strip_inline_citations(text) == "Studies show benefits for breaks."


def test_strip_multiple_paren_citations():
    text = "Found in (Smith, 2020) and (Jones et al., 2021)."
    assert strip_inline_citations(text) == "Found in and."


def test_strip_combined_paren_citation():
    text = "(Bennett, Gabriel, & Calderwood, 2020; Hunter & Wu, 2016) showed effects."
    assert strip_inline_citations(text) == "showed effects."


def test_strip_bracket_refs():
    assert strip_inline_citations("See [12] for details.") == "See for details."
    assert strip_inline_citations("[1, 2, 3] and [4-6]") == "and"


def test_strip_narrative_year_keeps_author():
    text = "Hunter and Wu (2016) showed that breaks help."
    assert strip_inline_citations(text) == "Hunter and Wu showed that breaks help."


def test_strip_running_author_header():
    text = "BIWER et al . The same finding was reported."
    assert strip_inline_citations(text) == "The same finding was reported."


def test_strip_bracket_with_page_number():
    """The form '[62, p. 123]' was a real survivor in our PDFs."""
    text = 'the optimum length of rest breaks" [62, p. 123], we would also'
    assert "[62" not in strip_inline_citations(text)
    assert "p. 123" not in strip_inline_citations(text)


def test_strip_bracket_with_page_number_and_newline():
    text = "the rest breaks [62,\np. 123], we would also"
    assert "p. 123" not in strip_inline_citations(text)


def test_strip_inline_url():
    text = "Some prose. https://doi.org/10.1371/journal.pone.0272460 More prose."
    cleaned = strip_inline_citations(text)
    assert "doi.org" not in cleaned
    assert "Some prose" in cleaned
    assert "More prose" in cleaned


def test_strip_journal_banner_midparagraph():
    text = "decreased fatigue [56, 57]. PLOS ONE Efficacy of micro-breaks. The"
    cleaned = strip_inline_citations(text)
    assert "PLOS ONE" not in cleaned


def test_strip_handles_doubled_period_after_strip():
    """Stripping '[17].' next to an existing '.' must not leave '..'"""
    text = "Bennett et al. [17]."
    cleaned = strip_inline_citations(text)
    assert ".." not in cleaned


def test_strip_normalizes_et_al_spacing():
    text = "Sluiter et al . [27] used the term."
    cleaned = strip_inline_citations(text)
    assert "et al." in cleaned
    assert "et al ." not in cleaned


def test_strip_idempotent_on_clean_prose():
    clean = "Microbreaks of even 30 seconds can improve performance."
    assert strip_inline_citations(clean) == clean


# --- chunk-level helpers -----------------------------------------------------

def test_count_noisy_substring_hits():
    text = "all rights reserved. journal homepage. corresponding author."
    assert count_noisy_substring_hits(text) >= 3


def test_count_citation_signals():
    text = "Smith et al. found this. (2020) and (1999) and Smith et al."
    assert count_citation_signals(text) >= 4


def test_looks_tabular_flags_stat_block():
    table = "\n".join([
        "Group 1   45.2   3.1",
        "Group 2   38.7   2.9",
        "Group 3   51.3   4.2",
        "Group 4   42.1   3.5",
        "Group 5   47.8   3.8",
        "Group 6   40.0   2.7",
    ])
    assert looks_tabular(table)


def test_looks_tabular_passes_prose():
    prose = (
        "This paragraph discusses focus and breaks. It contains several "
        "sentences of normal prose without numeric structure. Microbreaks "
        "of 30 seconds can improve performance on subsequent tasks. "
        "Cognitive recovery during work has been studied extensively. "
        "Short breaks help restore attention across many task types."
    )
    assert not looks_tabular(prose)
