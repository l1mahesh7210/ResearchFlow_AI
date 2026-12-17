
import pytest

from src.hybrid_search import reciprocal_rank_fusion


@pytest.fixture
def retrieval_results():
    """Provide simulated BM25 and semantic search results."""

    bm25_results = [
        {"chunk_id": "chunk_A", "text": "Document A"},
        {"chunk_id": "chunk_B", "text": "Document B"},
        {"chunk_id": "chunk_C", "text": "Document C"},
        {"chunk_id": "chunk_D", "text": "Document D"}
    ]

    semantic_results = [
        {"chunk_id": "chunk_B", "text": "Document B"},
        {"chunk_id": "chunk_A", "text": "Document A"},
        {"chunk_id": "chunk_E", "text": "Document E"},
        {"chunk_id": "chunk_C", "text": "Document C"}
    ]

    return [bm25_results, semantic_results]


def test_rrf_returns_results(retrieval_results):
    """Check that RRF returns a non-empty result list."""

    results = reciprocal_rank_fusion(
        retrieval_results=retrieval_results,
        rrf_k=60,
        top_k=5
    )

    assert isinstance(results, list)
    assert len(results) == 5


def test_rrf_result_structure(retrieval_results):
    """Check that every result has the required fields."""

    results = reciprocal_rank_fusion(
        retrieval_results=retrieval_results,
        rrf_k=60,
        top_k=5
    )

    for result in results:
        assert "rank" in result
        assert "chunk_id" in result
        assert "rrf_score" in result

        assert isinstance(result["chunk_id"], str)
        assert isinstance(result["rrf_score"], (int, float))


def test_rrf_unique_chunks(retrieval_results):
    """Check that duplicate chunks are combined."""

    results = reciprocal_rank_fusion(
        retrieval_results=retrieval_results,
        rrf_k=60,
        top_k=5
    )

    chunk_ids = [result["chunk_id"] for result in results]

    assert len(chunk_ids) == len(set(chunk_ids))

    assert set(chunk_ids) == {
        "chunk_A",
        "chunk_B",
        "chunk_C",
        "chunk_D",
        "chunk_E"
    }


def test_rrf_scores_are_positive(retrieval_results):
    """Check that all RRF scores are positive."""

    results = reciprocal_rank_fusion(
        retrieval_results=retrieval_results,
        rrf_k=60,
        top_k=5
    )

    for result in results:
        assert result["rrf_score"] > 0


def test_rrf_ranking_order(retrieval_results):
    """Check that results are ordered by descending RRF score."""

    results = reciprocal_rank_fusion(
        retrieval_results=retrieval_results,
        rrf_k=60,
        top_k=5
    )

    scores = [result["rrf_score"] for result in results]

    assert scores == sorted(scores, reverse=True)

    ranks = [result["rank"] for result in results]

    assert ranks == list(range(1, len(results) + 1))
