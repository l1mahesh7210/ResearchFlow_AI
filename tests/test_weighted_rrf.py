
import pytest

from src.hybrid_search import (
    reciprocal_rank_fusion,
    weighted_reciprocal_rank_fusion
)


@pytest.fixture
def retrieval_results():
    """Create sample BM25 and semantic rankings."""

    bm25_results = [
        {"chunk_id": "A", "text": "BM25 result A"},
        {"chunk_id": "B", "text": "BM25 result B"},
        {"chunk_id": "C", "text": "BM25 result C"},
        {"chunk_id": "D", "text": "BM25 result D"}
    ]

    semantic_results = [
        {"chunk_id": "B", "text": "Semantic result B"},
        {"chunk_id": "A", "text": "Semantic result A"},
        {"chunk_id": "E", "text": "Semantic result E"},
        {"chunk_id": "C", "text": "Semantic result C"}
    ]

    return [bm25_results, semantic_results]


def test_weighted_rrf_returns_results(retrieval_results):
    results = weighted_reciprocal_rank_fusion(
        retrieval_results,
        weights=[1.0, 2.0],
        rrf_k=60,
        top_k=5
    )

    assert isinstance(results, list)
    assert len(results) == 5


def test_weighted_rrf_result_structure(retrieval_results):
    results = weighted_reciprocal_rank_fusion(
        retrieval_results,
        weights=[1.0, 2.0],
        rrf_k=60,
        top_k=5
    )

    for result in results:
        assert "chunk_id" in result
        assert "weighted_rrf_score" in result
        assert "rank" in result


def test_weighted_rrf_combines_duplicate_chunks(retrieval_results):
    results = weighted_reciprocal_rank_fusion(
        retrieval_results,
        weights=[1.0, 2.0],
        top_k=5
    )

    chunk_ids = [result["chunk_id"] for result in results]

    assert len(chunk_ids) == len(set(chunk_ids))

    assert set(chunk_ids) == {"A", "B", "C", "D", "E"}


def test_weighted_rrf_scores_are_descending(retrieval_results):
    results = weighted_reciprocal_rank_fusion(
        retrieval_results,
        weights=[1.0, 2.0],
        top_k=5
    )

    scores = [
        result["weighted_rrf_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_equal_weights_match_original_rrf(retrieval_results):
    original = reciprocal_rank_fusion(
        retrieval_results,
        rrf_k=60,
        top_k=5
    )

    weighted = weighted_reciprocal_rank_fusion(
        retrieval_results,
        weights=[1.0, 1.0],
        rrf_k=60,
        top_k=5
    )

    assert [r["chunk_id"] for r in original] == [
        r["chunk_id"] for r in weighted
    ]

    for normal, weighted_result in zip(original, weighted):
        assert normal["rrf_score"] == pytest.approx(
            weighted_result["weighted_rrf_score"]
        )


def test_semantic_weight_increases_semantic_contribution(
    retrieval_results
):
    results = weighted_reciprocal_rank_fusion(
        retrieval_results,
        weights=[1.0, 2.0],
        rrf_k=60,
        top_k=5
    )

    result_b = next(
        result for result in results
        if result["chunk_id"] == "B"
    )

    expected_score = (
        1.0 / 62 +
        2.0 / 61
    )

    assert result_b["weighted_rrf_score"] == pytest.approx(
        expected_score
    )


def test_weighted_rrf_rejects_invalid_weight_count(retrieval_results):
    with pytest.raises(ValueError, match="Number of weights"):
        weighted_reciprocal_rank_fusion(
            retrieval_results,
            weights=[1.0]
        )


def test_weighted_rrf_rejects_nonpositive_weights(retrieval_results):
    with pytest.raises(ValueError, match="All weights must be positive"):
        weighted_reciprocal_rank_fusion(
            retrieval_results,
            weights=[1.0, 0.0]
        )


def test_weighted_rrf_rejects_invalid_top_k(retrieval_results):
    with pytest.raises(ValueError, match="top_k must be positive"):
        weighted_reciprocal_rank_fusion(
            retrieval_results,
            weights=[1.0, 2.0],
            top_k=0
        )
