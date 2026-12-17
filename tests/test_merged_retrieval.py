
import pytest

from src.retrieval_pipeline import (
    prepare_query_variations,
    deduplicate_candidates,
    generate_candidates,
    rerank_with_maximum_score,
    retrieve_relevant_chunks
)


class MockReranker:
    """Mock Cross-Encoder with predictable scores."""

    def predict(self, pairs):
        score_map = {
            "Passage A": 0.20,
            "Passage B": 0.95,
            "Passage C": 0.60,
            "Passage D": 0.40
        }

        return [
            score_map.get(pair[1], 0.10)
            for pair in pairs
        ]


class MockBM25:
    pass


class MockEmbeddingModel:
    pass


class MockIndex:
    pass


@pytest.fixture
def resources():
    """Create mock retrieval resources."""

    return {
        "chunks": [
            {"chunk_id": "A", "text": "Passage A"},
            {"chunk_id": "B", "text": "Passage B"},
            {"chunk_id": "C", "text": "Passage C"},
            {"chunk_id": "D", "text": "Passage D"}
        ],
        "bm25_index": MockBM25(),
        "faiss_index": MockIndex(),
        "metadata": [],
        "embedding_model": MockEmbeddingModel(),
        "reranker": MockReranker()
    }


def test_prepare_query_variations():
    queries = prepare_query_variations(
        "What is generative AI?",
        [
            "What are generative AI applications?",
            "What is generative AI?",
            "  What are its limitations?  "
        ]
    )

    assert len(queries) == 3
    assert queries[0] == "What is generative AI?"
    assert queries[1] == "What are generative AI applications?"
    assert queries[2] == "What are its limitations?"


def test_prepare_query_variations_removes_case_duplicates():
    queries = prepare_query_variations(
        "What is AI?",
        ["what is ai?", "What is AI?"]
    )

    assert len(queries) == 1


def test_prepare_query_variations_rejects_empty_query():
    with pytest.raises(ValueError):
        prepare_query_variations("")


def test_prepare_query_variations_rejects_invalid_variations():
    with pytest.raises(ValueError):
        prepare_query_variations(
            "What is AI?",
            ["Valid query", ""]
        )


def test_deduplicate_candidates():
    candidates = [
        {"chunk_id": "A", "text": "Passage A"},
        {"chunk_id": "B", "text": "Passage B"},
        {"chunk_id": "A", "text": "Duplicate A"},
        {"chunk_id": "C", "text": "Passage C"}
    ]

    results = deduplicate_candidates(candidates)

    assert len(results) == 3
    assert [item["chunk_id"] for item in results] == [
        "A", "B", "C"
    ]

    assert results[0]["text"] == "Passage A"


def test_deduplicate_candidates_ignores_missing_ids():
    candidates = [
        {"chunk_id": "A", "text": "Passage A"},
        {"text": "Missing ID"}
    ]

    results = deduplicate_candidates(candidates)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "A"


def test_generate_candidates(resources, monkeypatch):
    import src.retrieval_pipeline as pipeline

    def fake_keyword_search(query, bm25, chunks, top_k):
        return [
            {"chunk_id": "A", "text": "Passage A"},
            {"chunk_id": "B", "text": "Passage B"}
        ]

    def fake_semantic_search(
        query,
        model,
        index,
        metadata,
        top_k,
        context_window
    ):
        return [
            {"chunk_id": "B", "text": "Passage B"},
            {"chunk_id": "C", "text": "Passage C"}
        ]

    monkeypatch.setattr(
        pipeline,
        "search_keyword_chunks",
        fake_keyword_search
    )

    monkeypatch.setattr(
        pipeline,
        "search_similar_chunks",
        fake_semantic_search
    )

    results = generate_candidates(
        ["What is AI?"],
        resources,
        candidate_k=10
    )

    assert len(results) == 3

    assert {
        item["chunk_id"] for item in results
    } == {"A", "B", "C"}


def test_rerank_with_maximum_score(resources):
    candidates = [
        {"chunk_id": "A", "text": "Passage A"},
        {"chunk_id": "B", "text": "Passage B"},
        {"chunk_id": "C", "text": "Passage C"}
    ]

    results = rerank_with_maximum_score(
        candidates,
        ["Question 1", "Question 2"],
        resources["reranker"]
    )

    assert results[0]["chunk_id"] == "B"
    assert results[0]["cross_encoder_score"] == pytest.approx(0.95)

    scores = [
        result["cross_encoder_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_rerank_with_maximum_score_handles_empty_candidates(resources):
    results = rerank_with_maximum_score(
        [],
        ["Question 1"],
        resources["reranker"]
    )

    assert results == []


def test_retrieve_relevant_chunks(resources, monkeypatch):
    import src.retrieval_pipeline as pipeline

    def fake_generate_candidates(
        queries,
        resources,
        candidate_k=40
    ):
        return [
            {"chunk_id": "A", "text": "Passage A"},
            {"chunk_id": "B", "text": "Passage B"},
            {"chunk_id": "C", "text": "Passage C"},
            {"chunk_id": "D", "text": "Passage D"}
        ]

    monkeypatch.setattr(
        pipeline,
        "generate_candidates",
        fake_generate_candidates
    )

    results = retrieve_relevant_chunks(
        query="What is generative AI?",
        query_variations=["What are its applications?"],
        top_k=3,
        resources=resources
    )

    assert len(results) == 3

    assert results[0]["chunk_id"] == "B"

    assert [
        result["rank"] for result in results
    ] == [1, 2, 3]


def test_retrieve_relevant_chunks_rejects_invalid_top_k(resources):
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="What is AI?",
            top_k=0,
            resources=resources
        )


def test_retrieve_relevant_chunks_rejects_invalid_candidate_k(resources):
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="What is AI?",
            candidate_k=0,
            resources=resources
        )


def test_retrieve_relevant_chunks_rejects_invalid_scoring_limit(resources):
    with pytest.raises(ValueError):
        retrieve_relevant_chunks(
            query="What is AI?",
            max_scoring_queries=0,
            resources=resources
        )


def test_retrieve_relevant_chunks_returns_empty_when_no_candidates(
    resources,
    monkeypatch
):
    import src.retrieval_pipeline as pipeline

    monkeypatch.setattr(
        pipeline,
        "generate_candidates",
        lambda *args, **kwargs: []
    )

    results = retrieve_relevant_chunks(
        query="What is AI?",
        resources=resources
    )

    assert results == []
