"""Tests for evaluation.rationale_quality.

Covers the three sub-scores (cite_rate, specificity, grounding) plus
the consistency metric across multiple runs.
"""

from evaluation.rationale_quality import (
    cite_rate_score,
    consistency_from_recommendations,
    grounding_score,
    score_rationale,
    specificity_score,
)


def test_cite_rate_full_citation():
    rationale = "Based on chunk_a and chunk_b, recommend 30 min."
    assert cite_rate_score(rationale, ["chunk_a", "chunk_b"]) == 1.0


def test_cite_rate_partial():
    rationale = "Based on chunk_a, recommend 30 min."
    assert cite_rate_score(rationale, ["chunk_a", "chunk_b"]) == 0.5


def test_cite_rate_vacuously_true_when_no_evidence():
    """If no evidence was given, can't penalize for not citing."""
    assert cite_rate_score("any rationale", []) == 1.0


def test_specificity_picks_up_concrete_numbers():
    rationale = "Recommend a 45-minute coding block in the first work block at energy 4."
    score = specificity_score(rationale)
    assert score >= 0.5


def test_specificity_low_for_vague_rationale():
    rationale = "This should help you focus and work better."
    assert specificity_score(rationale) < 0.3


def test_grounding_zero_when_rationale_has_nothing_in_common():
    chunks = [{"text": "microbreaks reduce vigilance decrement"}]
    rationale = "we recommend taking time"
    assert grounding_score(rationale, chunks) == 0.0


def test_grounding_picks_up_chunk_concepts():
    chunks = [{"text": "microbreaks reduce vigilance decrement during sustained attention"}]
    rationale = "Based on microbreaks reducing vigilance, take a short break."
    # Two of the rationale's content tokens (microbreaks, vigilance) overlap
    assert grounding_score(rationale, chunks) > 0.2


def test_score_rationale_returns_all_three():
    chunks = [{"text": "microbreaks reduce vigilance decrement"}]
    rationale = "Recommend 45-minute coding with microbreaks at energy 4 to address vigilance."
    score = score_rationale(rationale, used_evidence=[], retrieved_chunks=chunks)
    assert 0 <= score.cite_rate <= 1
    assert 0 <= score.specificity <= 1
    assert 0 <= score.grounding <= 1
    assert 0 <= score.overall <= 1


def test_consistency_perfect_when_runs_identical():
    runs = [[30, 30, 30]] * 5
    out = consistency_from_recommendations(runs)
    assert out["spread"] == 0
    assert out["stdev"] == 0
    assert out["modal_match_rate"] == 1.0


def test_consistency_picks_up_drift():
    runs = [[30, 30, 30], [35, 30, 30], [25, 30, 30]]
    out = consistency_from_recommendations(runs)
    assert out["spread"] > 0
    assert out["stdev"] > 0
    assert out["modal_match_rate"] < 1.0
