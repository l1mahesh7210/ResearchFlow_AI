
import json
from pathlib import Path

from src.keyword_search import build_bm25_index
from src.semantic_search import (
    load_search_resources,
    load_embedding_model
)
from src.hybrid_search import (
    hybrid_search,
    weighted_hybrid_search
)


# --------------------------------------------------
# 1. LOAD PROJECT DATA
# --------------------------------------------------

print("=" * 75)
print("EQUAL-WEIGHT RRF vs WEIGHTED RRF")
print("=" * 75)

metadata_path = Path("data/processed/chunk_metadata.json")
index_path = Path("data/processed/faiss_index.bin")

with open(metadata_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print(f"\nTotal chunks loaded: {len(chunks)}")

# Build BM25 index.
bm25 = build_bm25_index(chunks)

print("BM25 index created successfully!")

# Load FAISS index and metadata.
index, metadata = load_search_resources(
    index_path,
    metadata_path
)

# Load embedding model.
print("\nLoading embedding model...")

model = load_embedding_model()

print("Embedding model loaded successfully!")


# --------------------------------------------------
# 2. TEST QUERIES
# --------------------------------------------------

queries = [
    "What are the limitations of generative AI?",
    "What is generative AI?",
    "What are the opportunities and risks of generative AI?",
    "How does generative AI differ from traditional AI?"
]


# --------------------------------------------------
# 3. EVALUATE BOTH METHODS
# --------------------------------------------------

for query_number, query in enumerate(queries, start=1):

    print("\n" + "=" * 75)
    print(f"QUERY {query_number}: {query}")
    print("=" * 75)

    # Original equal-weight RRF.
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

    # Semantic-heavy weighted RRF.
    weighted = weighted_hybrid_search(
        query=query,
        bm25=bm25,
        chunks=chunks,
        model=model,
        index=index,
        metadata=metadata,
        candidate_k=20,
        top_k=5,
        context_window=1,
        rrf_k=60,
        weights=[1.0, 2.0]
    )

    # Print original results.
    print("\nORIGINAL EQUAL-WEIGHT RRF")
    print("-" * 75)

    for result in original["results"]:

        print(
            f"Rank {result['rank']} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score {result['rrf_score']:.6f}"
        )

        print(result["text"][:250].replace("\n", " "))
        print()

    # Print weighted results.
    print("\nWEIGHTED RRF (BM25=1.0, SEMANTIC=2.0)")
    print("-" * 75)

    for result in weighted["results"]:

        print(
            f"Rank {result['rank']} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score {result['weighted_rrf_score']:.6f}"
        )

        print(result["text"][:250].replace("\n", " "))
        print()

    # Compare unique pages.
    original_pages = sorted({
        result["page_number"]
        for result in original["results"]
    })

    weighted_pages = sorted({
        result["page_number"]
        for result in weighted["results"]
    })

    # Compare retrieved chunk IDs.
    original_ids = {
        result["chunk_id"]
        for result in original["results"]
    }

    weighted_ids = {
        result["chunk_id"]
        for result in weighted["results"]
    }

    common_ids = original_ids.intersection(weighted_ids)

    print("\nCOMPARISON SUMMARY")
    print("-" * 75)

    print("Original unique pages:", original_pages)
    print("Weighted unique pages:", weighted_pages)

    print("Common chunks:", len(common_ids))
    print("Original-only chunks:", len(original_ids - weighted_ids))
    print("Weighted-only chunks:", len(weighted_ids - original_ids))


print("\n" + "=" * 75)
print("COMPARISON EVALUATION COMPLETED")
print("=" * 75)
