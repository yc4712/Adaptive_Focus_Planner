from retrieval.embed_index import cosine_similarity, keyword_score, lexical_rank


def test_cosine_similarity_identical_vectors():
    a = [1.0, 2.0, 3.0]
    assert cosine_similarity(a, a) == 1.0


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert cosine_similarity(a, b) == 0.0


def test_cosine_similarity_handles_empty_or_zero():
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_similarity_handles_mismatched_dims():
    assert cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0]) == 0.0


def test_keyword_score_full_overlap():
    assert keyword_score("focus break", "focus break helps") == 1.0


def test_keyword_score_partial_overlap():
    score = keyword_score("focus break recovery", "focus break helps")
    assert 0.6 < score < 0.7  # 2 of 3 query words matched


def test_keyword_score_no_overlap():
    assert keyword_score("focus break", "completely different topic") == 0.0


def test_keyword_score_empty_query():
    assert keyword_score("", "anything") == 0.0


def test_lexical_rank_orders_by_overlap():
    items = [
        {"id": "a", "text": "completely different topic"},
        {"id": "b", "text": "focus break recovery"},
        {"id": "c", "text": "focus only"},
    ]
    ranked = lexical_rank("focus break", items, top_k=3)
    assert ranked[0]["id"] == "b"


def test_lexical_rank_top_k_caps_results():
    items = [{"id": str(i), "text": f"word{i}"} for i in range(10)]
    assert len(lexical_rank("word3", items, top_k=2)) == 2
