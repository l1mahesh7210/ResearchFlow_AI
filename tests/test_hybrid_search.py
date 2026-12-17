
import json
from pathlib import Path

import pytest

from src.keyword_search import build_bm25_index
from src.embedding_generator import load_embedding_model
from src.semantic_search import load_search_resources
from src.hybrid_search import hybrid_search


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "chunk_metadata.json"
FAISS_PATH = PROJECT_ROOT / "data" / "processed" / "faiss_index.bin"


@pytest.fixture(scope="module")
def hybrid_resources():
    """Load the real document and retrieval resources once."""

    if not METADATA_PATH.exists():
        pytest.fail(f"Metadata file not found: {METADATA_PATH}")

    if not FAISS_PATH.exists():
        pytest.fail(f"FAISS index not found: {FAISS_PATH}")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    assert chunks, "No document chunks were loaded."

    bm25 = build_bm25_index(chunks)

    index, metadata = load_search_resources(
        str(FAISS_PATH),
        str(METADATA_PATH)
    )

    model = load_embedding_model()

    return {
        "chunks": chunks,
        "bm25": bm25,
        "index": index,
        "metadata": metadata,
        "model": model
    }


@pytest.mark.parametrize(
    "query",
    [
        "What are the limitations of generative AI?",
        "What is generative AI?",
        "What are the opportunities and risks of generative AI?",
        "How does generative AI differ from traditional AI?"
    ]
)
def test_hybrid_search_returns_valid_results(hybrid_resources, query):
    """Check the hybrid retrieval pipeline with real research queries."""

    output = hybrid_search(
        query=query,
        bm25=hybrid_resources["bm25"],
        chunks=hybrid_resources["chunks"],
        model=hybrid_resources["model"],
        index=hybrid_resources["index"],
        metadata=hybrid_resources["metadata"],
        candidate_k=20,
        top_k=5,
        context_window=1,
        rrf_k=60
    )

    assert isinstance(output, dict)

    assert output["query"] == query

    assert output["bm25_candidate_count"] > 0
    assert output["semantic_candidate_count"] > 0

    assert output["hybrid_result_count"] == len(output["results"])

    assert len(output["results"]) <= 5


def test_hybrid_search_result_structure(hybrid_resources):
    """Check the structure of every retrieved result."""

    output = hybrid_search(
        query="What is generative AI?",
        bm25=hybrid_resources["bm25"],
        chunks=hybrid_resources["chunks"],
        model=hybrid_resources["model"],
        index=hybrid_resources["index"],
        metadata=hybrid_resources["metadata"],
        candidate_k=20,
        top_k=5,
        context_window=1,
        rrf_k=60
    )

    for result in output["results"]:
        assert "chunk_id" in result
        assert "text" in result
        assert "page_number" in result
        assert "rank" in result
        assert "rrf_score" in result

        assert isinstance(result["text"], str)
        assert result["text"].strip()

        assert isinstance(result["page_number"], int)
        assert result["rank"] > 0
        assert result["rrf_score"] > 0


def test_hybrid_search_ranking_order(hybrid_resources):
    """Check that hybrid results are sorted by RRF score."""

    output = hybrid_search(
        query="What are the limitations of generative AI?",
        bm25=hybrid_resources["bm25"],
        chunks=hybrid_resources["chunks"],
        model=hybrid_resources["model"],
        index=hybrid_resources["index"],
        metadata=hybrid_resources["metadata"],
        candidate_k=20,
        top_k=5,
        context_window=1,
        rrf_k=60
    )

    scores = [
        result["rrf_score"]
        for result in output["results"]
    ]

    assert scores == sorted(scores, reverse=True)


def test_hybrid_search_rejects_empty_query(hybrid_resources):
    """Check that empty queries are rejected."""

    with pytest.raises(ValueError, match="Query cannot be empty"):
        hybrid_search(
            query="",
            bm25=hybrid_resources["bm25"],
            chunks=hybrid_resources["chunks"],
            model=hybrid_resources["model"],
            index=hybrid_resources["index"],
            metadata=hybrid_resources["metadata"]
        )
