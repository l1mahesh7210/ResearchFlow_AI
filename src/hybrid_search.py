
from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)

from src.semantic_search import search_similar_chunks


def reciprocal_rank_fusion(
    retrieval_results,
    rrf_k=60,
    top_k=5
):
    """
    Combine rankings from multiple retrieval systems
    using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    retrieval_results : list
        A list containing ranked result lists.
        Example: [bm25_results, semantic_results]

    rrf_k : int
        Ranking constant. Usually 60.

    top_k : int
        Number of final results to return.
    """

    if not retrieval_results:
        raise ValueError("Retrieval results cannot be empty.")

    if rrf_k < 0:
        raise ValueError("rrf_k cannot be negative.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    fused_scores = {}
    chunk_information = {}

    # Process each retrieval system.
    for results in retrieval_results:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            # Calculate reciprocal rank contribution.
            score = 1.0 / (rrf_k + rank)

            # Add contribution to the chunk's total score.
            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0) + score
            )

            # Preserve the original chunk information.
            if chunk_id not in chunk_information:
                chunk_information[chunk_id] = result.copy()

    # Sort chunks by their combined RRF score.
    ranked_chunk_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    final_results = []

    for chunk_id in ranked_chunk_ids[:top_k]:

        result = chunk_information[chunk_id].copy()

        result["rrf_score"] = fused_scores[chunk_id]
        result["rank"] = len(final_results) + 1

        final_results.append(result)

    return final_results


def weighted_reciprocal_rank_fusion(
    retrieval_results,
    weights=None,
    rrf_k=60,
    top_k=5
):
    """
    Combine multiple retrieval rankings using weighted RRF.

    Higher weights give more importance to a retrieval system.
    """

    if not retrieval_results:
        raise ValueError("Retrieval results cannot be empty.")

    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    # Use equal weights when weights are not provided.
    if weights is None:
        weights = [1.0] * len(retrieval_results)

    if len(weights) != len(retrieval_results):
        raise ValueError(
            "Number of weights must match retrieval systems."
        )

    if any(weight <= 0 for weight in weights):
        raise ValueError("All weights must be positive.")

    fused_scores = {}
    chunk_information = {}

    for system_index, results in enumerate(retrieval_results):

        weight = weights[system_index]

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            # Weighted Reciprocal Rank Fusion formula.
            score = weight / (rrf_k + rank)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0) + score
            )

            if chunk_id not in chunk_information:
                chunk_information[chunk_id] = result.copy()

    ranked_chunk_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    final_results = []

    for chunk_id in ranked_chunk_ids[:top_k]:

        result = chunk_information[chunk_id].copy()

        result["weighted_rrf_score"] = fused_scores[chunk_id]

        result["rank"] = len(final_results) + 1

        final_results.append(result)

    return final_results


def hybrid_search(
    query,
    bm25,
    chunks,
    model,
    index,
    metadata,
    candidate_k=10,
    top_k=5,
    context_window=1,
    rrf_k=60
):
    """
    Combine BM25 keyword retrieval and semantic retrieval
    using Reciprocal Rank Fusion.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if candidate_k > len(chunks):
        candidate_k = len(chunks)

    # STEP 1: BM25 retrieval
    bm25_results = search_keyword_chunks(
        query=query,
        bm25=bm25,
        chunks=chunks,
        top_k=candidate_k
    )

    # STEP 2: Semantic retrieval
    semantic_results = search_similar_chunks(
        query=query,
        model=model,
        index=index,
        metadata=metadata,
        top_k=candidate_k,
        context_window=context_window
    )

    # STEP 3: Combine rankings using RRF
    hybrid_results = reciprocal_rank_fusion(
        retrieval_results=[
            bm25_results,
            semantic_results
        ],
        rrf_k=rrf_k,
        top_k=top_k
    )

    return {
        "query": query,
        "bm25_candidate_count": len(bm25_results),
        "semantic_candidate_count": len(semantic_results),
        "hybrid_result_count": len(hybrid_results),
        "results": hybrid_results
    }



def weighted_hybrid_search(
    query,
    bm25,
    chunks,
    model,
    index,
    metadata,
    candidate_k=20,
    top_k=5,
    context_window=1,
    rrf_k=60,
    weights=None
):
    """
    Hybrid search using weighted Reciprocal Rank Fusion.

    Default weights:
        BM25 = 1.0
        Semantic = 2.0
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not chunks:
        raise ValueError("Chunks cannot be empty.")

    candidate_k = min(candidate_k, len(chunks))

    if weights is None:
        weights = [1.0, 2.0]

    if len(weights) != 2:
        raise ValueError(
            "Weights must contain exactly two values: BM25 and semantic."
        )

    # 1. Retrieve keyword results.
    bm25_results = search_keyword_chunks(
        query,
        bm25,
        chunks,
        top_k=candidate_k
    )

    # 2. Retrieve semantic results.
    semantic_results = search_similar_chunks(
        query,
        model,
        index,
        metadata,
        top_k=candidate_k,
        context_window=context_window
    )

    # 3. Combine rankings using weighted RRF.
    weighted_results = weighted_reciprocal_rank_fusion(
        [bm25_results, semantic_results],
        weights=weights,
        rrf_k=rrf_k,
        top_k=top_k
    )

    return {
        "query": query,
        "bm25_candidates": len(bm25_results),
        "semantic_candidates": len(semantic_results),
        "weighted_results_count": len(weighted_results),
        "weights": weights,
        "results": weighted_results
    }

