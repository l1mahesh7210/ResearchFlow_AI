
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

from src.cross_encoder_reranker import load_cross_encoder


QUERIES = [
    "What is the difference between generative AI and traditional AI?",

    "How does generative AI differ from analytic AI?",

    "What is the difference between decision-making AI "
    "and content-creation AI?",

    "Compare traditional AI decision-making tasks with "
    "generative AI content creation tasks.",

    "What tasks can analytic AI and generative AI perform?"
]

CANDIDATE_K = 20

TARGET_PAGE = 6
TARGET_CHUNK = 8


def load_chunks():

    path = Path("data/processed/chunks.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["chunks"]


def print_top_results(results, title):

    print("\n" + title)

    for rank, result in enumerate(results[:5], start=1):

        print(
            f"Rank {rank} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score: {result['score']:.6f}"
        )


def rank_candidates(candidates, scores):

    results = []

    for candidate, score in zip(candidates, scores):

        result = candidate.copy()
        result["score"] = float(score)

        results.append(result)

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results


def get_target_rank(results, target_id):

    for rank, result in enumerate(results, start=1):

        if result["chunk_id"] == target_id:
            return rank

    return None


def main():

    print("=" * 75)
    print("Q4 MULTI-QUERY SCORE AGGREGATION TEST")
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
    # EXPERIMENT 1: MULTI-QUERY CANDIDATE GENERATION
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 1: CANDIDATE GENERATION")
    print("=" * 75)

    candidate_map = {}

    for number, query in enumerate(QUERIES, start=1):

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

            candidate_map.setdefault(
                result["chunk_id"],
                result
            )

        print(
            "Unique candidates accumulated:",
            len(candidate_map)
        )

    candidates = list(candidate_map.values())

    print("\nFinal candidate count:", len(candidates))
    print("Target retrieved:", target_id in candidate_map)

    if target_id not in candidate_map:

        print("Target missing. Test cannot continue.")
        return

    # --------------------------------------------------
    # EXPERIMENT 2: CROSS-ENCODER SCORES FOR EACH QUERY
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 2: CROSS-ENCODER SCORING")
    print("=" * 75)

    all_query_scores = []

    for number, query in enumerate(QUERIES, start=1):

        print(f"\nScoring with query {number}: {query}")

        pairs = [
            [query, candidate["text"]]
            for candidate in candidates
        ]

        scores = reranker.predict(pairs)

        all_query_scores.append(
            [float(score) for score in scores]
        )

        print("Candidates scored:", len(scores))

    # --------------------------------------------------
    # EXPERIMENT 3: ORIGINAL QUERY BASELINE
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 3: ORIGINAL QUERY BASELINE")
    print("=" * 75)

    original_scores = all_query_scores[0]

    original_results = rank_candidates(
        candidates,
        original_scores
    )

    original_rank = get_target_rank(
        original_results,
        target_id
    )

    print("Target rank:", original_rank)

    print_top_results(
        original_results,
        "ORIGINAL QUERY TOP 5"
    )

    # --------------------------------------------------
    # EXPERIMENT 4: MAXIMUM SCORE AGGREGATION
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 4: MAXIMUM SCORE AGGREGATION")
    print("=" * 75)

    max_scores = [
        max(scores)
        for scores in zip(*all_query_scores)
    ]

    max_results = rank_candidates(
        candidates,
        max_scores
    )

    max_rank = get_target_rank(
        max_results,
        target_id
    )

    print("Target rank:", max_rank)

    print_top_results(
        max_results,
        "MAXIMUM SCORE TOP 5"
    )

    # --------------------------------------------------
    # EXPERIMENT 5: AVERAGE SCORE AGGREGATION
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("EXPERIMENT 5: AVERAGE SCORE AGGREGATION")
    print("=" * 75)

    mean_scores = [
        sum(scores) / len(scores)
        for scores in zip(*all_query_scores)
    ]

    mean_results = rank_candidates(
        candidates,
        mean_scores
    )

    mean_rank = get_target_rank(
        mean_results,
        target_id
    )

    print("Target rank:", mean_rank)

    print_top_results(
        mean_results,
        "AVERAGE SCORE TOP 5"
    )

    # --------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL TARGET RANK COMPARISON")
    print("=" * 75)

    print("Original query:", original_rank)
    print("Maximum score:", max_rank)
    print("Average score:", mean_rank)

    print("\nMULTI-QUERY SCORE AGGREGATION TEST COMPLETED")


if __name__ == "__main__":
    main()
