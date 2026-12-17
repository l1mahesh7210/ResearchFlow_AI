
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)

from src.semantic_search import (
    load_search_resources,
    search_similar_chunks
)

from src.cross_encoder_reranker import (
    load_cross_encoder,
    rerank_results
)


ORIGINAL_QUERY = (
    "What is the difference between generative AI "
    "and traditional AI?"
)

BEST_QUERY = (
    "What tasks can analytic AI and generative AI perform?"
)

QUERY_VARIATIONS = [
    "How does generative AI differ from analytic AI?",

    "What is the difference between decision-making AI "
    "and content-creation AI?",

    "Compare traditional AI decision-making tasks with "
    "generative AI content creation tasks.",

    BEST_QUERY
]

CANDIDATE_K = 20

TARGET_PAGE = 6
TARGET_CHUNK = 8


def load_chunks():

    path = Path("data/processed/chunks.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["chunks"]


def print_target_rank(results, target_id):

    target_rank = next(
        (
            rank
            for rank, result in enumerate(results, start=1)
            if result["chunk_id"] == target_id
        ),
        None
    )

    if target_rank is None:
        print("Target not found in results.")
        return

    target_result = next(
        result for result in results
        if result["chunk_id"] == target_id
    )

    print("Target rank:", target_rank)

    print(
        "Target score:",
        round(target_result["cross_encoder_score"], 6)
    )


def print_top_results(results, limit=5):

    for result in results[:limit]:

        print(
            f"Rank {result['rank']} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score: {result['cross_encoder_score']:.6f}"
        )


def main():

    print("=" * 75)
    print("Q4 MULTI-QUERY RETRIEVAL EXPERIMENT")
    print("=" * 75)

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    bm25 = build_bm25_index(chunks)

    index, metadata = load_search_resources(
        "data/processed/faiss_index.bin",
        "data/processed/chunk_metadata.json"
    )

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    print("\nLoading Cross-Encoder...")

    reranker = load_cross_encoder()

    target = next(
        chunk for chunk in metadata
        if chunk["page_number"] == TARGET_PAGE
        and chunk["chunk_number"] == TARGET_CHUNK
    )

    target_id = target["chunk_id"]

    print("\nTarget:", target_id)

    # --------------------------------------------------
    # EXPERIMENT 1: Original query only
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 1: ORIGINAL QUERY ONLY")
    print("=" * 75)

    bm25_results = search_keyword_chunks(
        query=ORIGINAL_QUERY,
        bm25=bm25,
        chunks=chunks,
        top_k=CANDIDATE_K
    )

    semantic_results = search_similar_chunks(
        query=ORIGINAL_QUERY,
        model=embedding_model,
        index=index,
        metadata=metadata,
        top_k=CANDIDATE_K,
        context_window=0
    )

    original_candidates = {}

    for result in bm25_results + semantic_results:
        original_candidates.setdefault(
            result["chunk_id"],
            result
        )

    original_candidates = list(original_candidates.values())

    print("Unique candidates:", len(original_candidates))
    print("Target retrieved:", target_id in {
        result["chunk_id"] for result in original_candidates
    })

    # --------------------------------------------------
    # EXPERIMENT 2: Multi-query candidate generation
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 2: MULTI-QUERY CANDIDATE GENERATION")
    print("=" * 75)

    combined_candidates = {}

    for number, query in enumerate(QUERY_VARIATIONS, start=1):

        print(f"\nRetrieval query {number}: {query}")

        bm25_results = search_keyword_chunks(
            query=query,
            bm25=bm25,
            chunks=chunks,
            top_k=CANDIDATE_K
        )

        semantic_results = search_similar_chunks(
            query=query,
            model=embedding_model,
            index=index,
            metadata=metadata,
            top_k=CANDIDATE_K,
            context_window=0
        )

        for result in bm25_results + semantic_results:

            combined_candidates.setdefault(
                result["chunk_id"],
                result
            )

        print(
            "Unique candidates accumulated:",
            len(combined_candidates)
        )

    combined_candidates = list(combined_candidates.values())

    print("\nFinal multi-query candidate count:", len(combined_candidates))

    print(
        "Target in combined pool:",
        target_id in {
            result["chunk_id"] for result in combined_candidates
        }
    )

    # --------------------------------------------------
    # EXPERIMENT 3: Rerank using original query
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 3: RERANK WITH ORIGINAL QUERY")
    print("=" * 75)

    original_reranked = rerank_results(
        query=ORIGINAL_QUERY,
        candidates=combined_candidates,
        reranker=reranker,
        top_k=len(combined_candidates)
    )

    print_target_rank(original_reranked, target_id)

    print("\nTop 5 results:")

    print_top_results(original_reranked)

    # --------------------------------------------------
    # EXPERIMENT 4: Rerank using best reformulated query
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 4: RERANK WITH BEST REFORMULATED QUERY")
    print("=" * 75)

    improved_reranked = rerank_results(
        query=BEST_QUERY,
        candidates=combined_candidates,
        reranker=reranker,
        top_k=len(combined_candidates)
    )

    print_target_rank(improved_reranked, target_id)

    print("\nTop 5 results:")

    print_top_results(improved_reranked)

    print("\n" + "=" * 75)
    print("MULTI-QUERY RETRIEVAL EXPERIMENT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
