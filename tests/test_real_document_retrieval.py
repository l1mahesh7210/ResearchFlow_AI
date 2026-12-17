
from pathlib import Path

from src.semantic_search import (
    load_search_resources,
    search_similar_chunks,
    filter_search_results
)

from src.embedding_generator import load_embedding_model


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDEX_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "faiss_index.bin"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunk_metadata.json"
)


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

TOP_K = 5
SIMILARITY_THRESHOLD = 0.50

QUESTIONS = [
    "What is generative AI?",

    "What are the opportunities and risks "
    "of generative AI?",

    "How does generative AI differ from "
    "traditional AI?"
]


# --------------------------------------------------
# 3. LOAD SEARCH RESOURCES
# --------------------------------------------------

print("=" * 70)
print("REAL DOCUMENT RETRIEVAL EVALUATION")
print("=" * 70)

print("\nLoading FAISS index and metadata...")

index, metadata = load_search_resources(
    INDEX_PATH,
    METADATA_PATH
)


# --------------------------------------------------
# 4. LOAD EMBEDDING MODEL
# --------------------------------------------------

print("\nLoading embedding model...")

model = load_embedding_model()

print("Embedding model loaded successfully.")


# --------------------------------------------------
# 5. PERFORM SEMANTIC SEARCH
# --------------------------------------------------

for question_number, query in enumerate(QUESTIONS, start=1):

    print("\n" + "=" * 70)

    print(f"QUESTION {question_number}: {query}")

    print("=" * 70)

    results = search_similar_chunks(
        query=query,
        model=model,
        index=index,
        metadata=metadata,
        top_k=TOP_K,
        context_window=1
    )

    print("\nRetrieved results:", len(results))

    # Display all initial results.
    print("\nINITIAL SEARCH RESULTS")

    for result in results:

        print("\nRank:", result["rank"])

        print(
            "Similarity:",
            round(result["similarity_score"], 4)
        )

        print("Page:", result["page_number"])

        print("Chunk ID:", result["chunk_id"])

    # Apply similarity filtering.
    filtered_results = filter_search_results(
        results,
        threshold=SIMILARITY_THRESHOLD
    )

    print("\nFILTERED RESULTS")

    print(
        "Results retained:",
        len(filtered_results),
        "/",
        len(results)
    )

    # Display relevant content.
    for result in filtered_results:

        print("\n" + "-" * 60)

        print("Rank:", result["rank"])

        print(
            "Similarity:",
            round(result["similarity_score"], 4)
        )

        print("Page:", result["page_number"])

        print("\nMATCHED CHUNK:")

        print(result["text"])

        print("\nEXPANDED CONTEXT:")

        print(result["expanded_text"])

    if not filtered_results:
        print("\nNo results passed the similarity threshold.")

print("\n" + "=" * 70)
print("REAL DOCUMENT RETRIEVAL EVALUATION COMPLETED")
print("=" * 70)
