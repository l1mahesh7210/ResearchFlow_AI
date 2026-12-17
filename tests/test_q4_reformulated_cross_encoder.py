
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


QUERIES = {
    "Original query":
        "What is the difference between generative AI "
        "and traditional AI?",

    "Improved query":
        "Compare traditional AI decision-making tasks "
        "with generative AI content creation tasks."
}

CANDIDATE_K = 20
TARGET_PAGE = 6
TARGET_CHUNK = 8


def load_chunks():

    path = Path("data/processed/chunks.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["chunks"]


def main():

    print("=" * 75)
    print("Q4 REFORMULATED CROSS-ENCODER COMPARISON")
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

    print("\nTarget passage:", target_id)

    for query_name, query in QUERIES.items():

        print("\n" + "=" * 75)
        print(query_name)
        print("Query:", query)
        print("=" * 75)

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

        candidate_map = {}

        for result in bm25_results + semantic_results:
            candidate_map.setdefault(
                result["chunk_id"],
                result
            )

        candidates = list(candidate_map.values())

        print("\nBM25 candidates:", len(bm25_results))
        print("Semantic candidates:", len(semantic_results))
        print("Unique candidates:", len(candidates))
        print("Target in candidate pool:", target_id in candidate_map)

        if target_id not in candidate_map:
            print("Target missing. Cannot evaluate reranking.")
            continue

        reranked = rerank_results(
            query=query,
            candidates=candidates,
            reranker=reranker,
            top_k=len(candidates)
        )

        target_rank = next(
            rank
            for rank, result in enumerate(reranked, start=1)
            if result["chunk_id"] == target_id
        )

        target_result = next(
            result
            for result in reranked
            if result["chunk_id"] == target_id
        )

        print("\nCross-Encoder target rank:", target_rank)

        print(
            "Cross-Encoder target score:",
            round(target_result["cross_encoder_score"], 6)
        )

        print("\nTOP 5 RERANKED RESULTS")

        for result in reranked[:5]:

            print(
                f"Rank {result['rank']} | "
                f"Page {result['page_number']} | "
                f"Chunk {result['chunk_number']} | "
                f"Score: {result['cross_encoder_score']:.6f}"
            )

    print("\n" + "=" * 75)
    print("CROSS-ENCODER QUERY COMPARISON COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
