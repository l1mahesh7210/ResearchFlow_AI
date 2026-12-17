
import json
from pathlib import Path
from functools import lru_cache

from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)

from src.semantic_search import (
    load_search_resources,
    search_similar_chunks
)

from src.embedding_generator import load_embedding_model
from src.cross_encoder_reranker import load_cross_encoder


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"
INDEX_PATH = ROOT_DIR / "data" / "processed" / "faiss_index.bin"
METADATA_PATH = ROOT_DIR / "data" / "processed" / "chunk_metadata.json"


# =========================================================
# LOAD RETRIEVAL RESOURCES
# =========================================================

@lru_cache(maxsize=1)
def load_retrieval_resources():
    """
    Load all retrieval resources once and reuse them.

    Resources:
    - Document chunks
    - BM25 keyword index
    - FAISS semantic index
    - Chunk metadata
    - Embedding model
    - Cross-Encoder model
    """

    print("\nLoading retrieval resources...")

    # Load document chunks
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunk_data = json.load(file)

    chunks = chunk_data["chunks"]

    print(f"Document chunks loaded: {len(chunks)}")

    # Build BM25 index
    bm25_index = build_bm25_index(chunks)

    # Load FAISS index and metadata
    faiss_index, metadata = load_search_resources(
        str(INDEX_PATH),
        str(METADATA_PATH)
    )

    # Load embedding model
    embedding_model = load_embedding_model()

    # Load Cross-Encoder
    reranker = load_cross_encoder()

    print("\nAll retrieval resources loaded successfully.")

    return {
        "chunks": chunks,
        "bm25_index": bm25_index,
        "faiss_index": faiss_index,
        "metadata": metadata,
        "embedding_model": embedding_model,
        "reranker": reranker
    }


# =========================================================
# PREPARE QUERY VARIATIONS
# =========================================================

def prepare_query_variations(query, query_variations=None):
    """
    Validate and prepare query variations.

    The original query is always included.
    Duplicate variations are removed.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if query_variations is None:
        query_variations = []

    if not isinstance(query_variations, (list, tuple)):
        raise ValueError("query_variations must be a list or tuple.")

    queries = [query.strip()]

    for variation in query_variations:

        if not isinstance(variation, str) or not variation.strip():
            raise ValueError(
                "Every query variation must be a non-empty string."
            )

        cleaned_variation = variation.strip()

        if cleaned_variation.casefold() not in {
            existing.casefold() for existing in queries
        }:
            queries.append(cleaned_variation)

    return queries


# =========================================================
# REMOVE DUPLICATE CANDIDATES
# =========================================================

def deduplicate_candidates(candidates):
    """
    Remove duplicate chunks using chunk_id.

    The first occurrence of each chunk is retained.
    """

    unique_candidates = {}
    
    for candidate in candidates:

        chunk_id = candidate.get("chunk_id")

        if chunk_id is None:
            continue

        if chunk_id not in unique_candidates:
            unique_candidates[chunk_id] = candidate

    return list(unique_candidates.values())


# =========================================================
# GENERATE BM25 + SEMANTIC CANDIDATES
# =========================================================

def generate_candidates(
    queries,
    resources,
    candidate_k=40
):
    """
    Retrieve candidates using BM25 and semantic search
    for every query variation.
    """

    all_candidates = []

    for query in queries:

        print(f"\nSearching query: {query}")

        # BM25 keyword retrieval
        keyword_results = search_keyword_chunks(
            query,
            resources["bm25_index"],
            resources["chunks"],
            top_k=candidate_k
        )

        # Semantic retrieval
        semantic_results = search_similar_chunks(
            query,
            resources["embedding_model"],
            resources["faiss_index"],
            resources["metadata"],
            top_k=candidate_k,
            context_window=0
        )

        all_candidates.extend(keyword_results)
        all_candidates.extend(semantic_results)

    unique_candidates = deduplicate_candidates(all_candidates)

    print(f"\nTotal candidates before deduplication: {len(all_candidates)}")
    print(f"Unique candidates after deduplication: {len(unique_candidates)}")

    return unique_candidates


# =========================================================
# CROSS-ENCODER MAXIMUM SCORE AGGREGATION
# =========================================================

def rerank_with_maximum_score(
    candidates,
    scoring_queries,
    reranker
):
    """
    Score every candidate against each scoring query.

    The maximum Cross-Encoder score is used as the
    final relevance score for each candidate.
    """

    if not candidates:
        return []

    score_matrix = []

    for query in scoring_queries:

        pairs = [
            [query, candidate["text"]]
            for candidate in candidates
        ]

        scores = reranker.predict(pairs)

        score_matrix.append([
            float(score) for score in scores
        ])

    # Maximum score across all scoring queries
    reranked_results = []

    for candidate_index, candidate in enumerate(candidates):

        candidate_scores = [
            scores[candidate_index]
            for scores in score_matrix
        ]

        result = candidate.copy()

        result["cross_encoder_score"] = max(candidate_scores)

        reranked_results.append(result)

    reranked_results.sort(
        key=lambda item: item["cross_encoder_score"],
        reverse=True
    )

    return reranked_results


# =========================================================
# FINAL RETRIEVAL FUNCTION
# =========================================================

def retrieve_relevant_chunks(
    query,
    query_variations=None,
    top_k=5,
    candidate_k=40,
    max_scoring_queries=4,
    resources=None
):
    """
    Complete retrieval pipeline.

    Steps:
    1. Prepare query variations.
    2. Generate BM25 and semantic candidates.
    3. Remove duplicate chunks.
    4. Select scoring queries.
    5. Apply Cross-Encoder maximum-score aggregation.
    6. Return top-k chunks.
    """

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not isinstance(candidate_k, int) or candidate_k <= 0:
        raise ValueError("candidate_k must be a positive integer.")

    if (
        not isinstance(max_scoring_queries, int)
        or max_scoring_queries <= 0
    ):
        raise ValueError(
            "max_scoring_queries must be a positive integer."
        )

    # Load resources if not supplied
    if resources is None:
        resources = load_retrieval_resources()

    # Prepare queries
    queries = prepare_query_variations(
        query,
        query_variations
    )

    # Candidate generation uses every variation
    candidates = generate_candidates(
        queries,
        resources,
        candidate_k=candidate_k
    )

    if not candidates:
        return []

    # Score using a maximum of four queries by default.
    # The original query is always the first scoring query.
    scoring_queries = queries[:max_scoring_queries]

    print("\nScoring queries:")
    for scoring_query in scoring_queries:
        print(f"- {scoring_query}")

    # Cross-Encoder reranking with maximum aggregation
    reranked_results = rerank_with_maximum_score(
        candidates,
        scoring_queries,
        resources["reranker"]
    )

    # Select final results
    final_results = reranked_results[:top_k]

    for rank, result in enumerate(final_results, start=1):
        result["rank"] = rank

    return final_results
