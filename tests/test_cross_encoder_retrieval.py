
import json
from pathlib import Path

from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)

from src.semantic_search import (
    load_search_resources,
    load_embedding_model,
    search_similar_chunks
)

from src.hybrid_search import hybrid_search

from src.cross_encoder_reranker import (
    load_cross_encoder,
    rerank_results
)


# --------------------------------------------------
# 1. LOAD PROJECT DATA
# --------------------------------------------------

print("=" * 75)
print("CROSS-ENCODER REAL DOCUMENT RETRIEVAL")
print("=" * 75)

metadata_path = Path("data/processed/chunk_metadata.json")
index_path = Path("data/processed/faiss_index.bin")

with open(metadata_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print(f"\nTotal chunks loaded: {len(chunks)}")


# --------------------------------------------------
# 2. LOAD RETRIEVAL RESOURCES
# --------------------------------------------------

bm25 = build_bm25_index(chunks)

print("BM25 index created successfully!")

index, metadata = load_search_resources(
    index_path,
    metadata_path
)

model = load_embedding_model()

print("Embedding model loaded successfully!")


# --------------------------------------------------
# 3. LOAD CROSS-ENCODER
# --------------------------------------------------

print("\nLoading Cross-Encoder...")

reranker = load_cross_encoder()

print("Cross-Encoder loaded successfully!")


# --------------------------------------------------
# 4. TEST QUERIES
# --------------------------------------------------

queries = [
    "What are the limitations of generative AI?",
    "What is generative AI?",
    "What are the opportunities and risks of generative AI?",
    "How does generative AI differ from traditional AI?"
]


# --------------------------------------------------
# 5. RETRIEVE AND RERANK
# --------------------------------------------------

for query_number, query in enumerate(queries, start=1):

    print("\n" + "=" * 75)
    print(f"QUERY {query_number}: {query}")
    print("=" * 75)

    # ----------------------------------------------
    # A. Original equal-weight RRF baseline
    # ----------------------------------------------

    original = hybrid_search(
        query=query,
        bm25=bm25,
        chunks=chunks,
        model=model,
        index=index,
        metadata=metadata,
        candidate_k=20,
        top_k=5,
        context_window=1,
        rrf_k=60
    )

    # ----------------------------------------------
    # B. Retrieve BM25 candidates
    # ----------------------------------------------

    bm25_results = search_keyword_chunks(
        query,
        bm25,
        chunks,
        top_k=20
    )

    # ----------------------------------------------
    # C. Retrieve semantic candidates
    # ----------------------------------------------

    semantic_results = search_similar_chunks(
        query,
        model,
        index,
        metadata,
        top_k=20,
        context_window=1
    )

    # ----------------------------------------------
    # D. Combine and deduplicate candidates
    # ----------------------------------------------

    candidate_dictionary = {}

    for result in bm25_results + semantic_results:

        chunk_id = result["chunk_id"]

        if chunk_id not in candidate_dictionary:
            candidate_dictionary[chunk_id] = result

    candidates = list(candidate_dictionary.values())

    print("\nCANDIDATE POOL")
    print("-" * 75)

    print("BM25 candidates:", len(bm25_results))
    print("Semantic candidates:", len(semantic_results))
    print("Unique candidates:", len(candidates))

    # ----------------------------------------------
    # E. Cross-Encoder reranking
    # ----------------------------------------------

    reranked_results = rerank_results(
        query=query,
        candidates=candidates,
        reranker=reranker,
        top_k=5
    )

    # ----------------------------------------------
    # F. Display original RRF results
    # ----------------------------------------------

    print("\nORIGINAL EQUAL-WEIGHT RRF")
    print("-" * 75)

    for result in original["results"]:

        print(
            f"Rank {result['rank']} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score {result['rrf_score']:.6f}"
        )

        print(result["text"][:220].replace("\n", " "))
        print()

    # ----------------------------------------------
    # G. Display Cross-Encoder results
    # ----------------------------------------------

    print("\nCROSS-ENCODER RERANKED RESULTS")
    print("-" * 75)

    for result in reranked_results:

        print(
            f"Rank {result['rank']} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score {result['cross_encoder_score']:.6f}"
        )

        print(result["text"][:300].replace("\n", " "))
        print()

    # ----------------------------------------------
    # H. Compare retrieved chunks
    # ----------------------------------------------

    original_ids = {
        result["chunk_id"]
        for result in original["results"]
    }

    reranked_ids = {
        result["chunk_id"]
        for result in reranked_results
    }

    common_ids = original_ids.intersection(reranked_ids)

    print("\nCOMPARISON SUMMARY")
    print("-" * 75)

    print("Original RRF top 5:", len(original_ids))
    print("Cross-Encoder top 5:", len(reranked_ids))
    print("Common chunks:", len(common_ids))
    print("RRF-only chunks:", len(original_ids - reranked_ids))
    print("Cross-Encoder-only chunks:", len(reranked_ids - original_ids))


print("\n" + "=" * 75)
print("CROSS-ENCODER REAL DOCUMENT TEST COMPLETED")
print("=" * 75)
