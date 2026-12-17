
import pytest

from src.cross_encoder_reranker import rerank_results


class MockReranker:
    """Simulate Cross-Encoder relevance predictions."""

    def predict(self, pairs):
        return [0.20, 0.95, 0.60, 0.40]


@pytest.fixture
def candidates():
    return [
        {"chunk_id": "A", "text": "Passage about generative AI."},
        {"chunk_id": "B", "text": "Passage about AI limitations."},
        {"chunk_id": "C", "text": "Passage about AI applications."},
        {"chunk_id": "D", "text": "Passage about traditional AI."}
    ]


@pytest.fixture
def reranker():
    return MockReranker()


def test_reranker_returns_results(candidates, reranker):
    results = rerank_results(
        query="What are AI limitations?",
        candidates=candidates,
        reranker=reranker,
        top_k=3
    )

    assert isinstance(results, list)
    assert len(results) == 3


def test_reranker_sorts_by_relevance(candidates, reranker):
    results = rerank_results(
        query="What are AI limitations?",
        candidates=candidates,
        reranker=reranker,
        top_k=4
    )

    scores = [
        result["cross_encoder_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_reranker_assigns_correct_ranks(candidates, reranker):
    results = rerank_results(
        query="What are AI limitations?",
        candidates=candidates,
        reranker=reranker,
        top_k=4
    )

    ranks = [result["rank"] for result in results]

    assert ranks == [1, 2, 3, 4]


def test_reranker_selects_most_relevant_passage(candidates, reranker):
    results = rerank_results(
        query="What are AI limitations?",
        candidates=candidates,
        reranker=reranker,
        top_k=1
    )

    assert results[0]["chunk_id"] == "B"
    assert results[0]["cross_encoder_score"] == 0.95


def test_reranker_handles_empty_candidates(reranker):
    results = rerank_results(
        query="What is generative AI?",
        candidates=[],
        reranker=reranker,
        top_k=5
    )

    assert results == []


def test_reranker_rejects_empty_query(candidates, reranker):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        rerank_results(
            query="",
            candidates=candidates,
            reranker=reranker
        )


def test_reranker_rejects_invalid_top_k(candidates, reranker):
    with pytest.raises(ValueError, match="top_k must be positive"):
        rerank_results(
            query="What is generative AI?",
            candidates=candidates,
            reranker=reranker,
            top_k=0
        )


def test_reranker_does_not_modify_original_candidates(
    candidates,
    reranker
):
    original_candidates = [
        candidate.copy()
        for candidate in candidates
    ]

    rerank_results(
        query="What is generative AI?",
        candidates=candidates,
        reranker=reranker,
        top_k=4
    )

    assert candidates == original_candidates
