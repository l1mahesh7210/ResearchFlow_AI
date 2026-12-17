
import json
from pathlib import Path

from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)

from src.semantic_search import (
    load_search_resources,
    search_similar_chunks
)

from src.embedding_generator import load_embedding_model


def display_results(title, results, score_key):

    print("\n" + title)
    print("-" * 70)

    for result in results:

        print(
            f"Rank: {result['rank']} | "
            f"Score: {result[score_key]:.6f} | "
            f"Page: {result['page_number']} | "
            f"Chunk: {result['chunk_number']}"
        )

        print("Chunk ID:", result["chunk_id"])

        print("Preview:", result["text"][:180])

        print()


def main():

    print("=" * 70)
    print("BM25 VS SEMANTIC SEARCH DIAGNOSTICS")
    print("=" * 70)

    metadata_path = Path(
        "data/processed/chunk_metadata.json"
    )

    with open(metadata_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Total chunks:", len(chunks))

    # Build BM25 index
    bm25 = build_bm25_index(chunks)

    print("BM25 index created!")

    # Load FAISS resources
    index, metadata = load_search_resources(
        "data/processed/faiss_index.bin",
        "data/processed/chunk_metadata.json"
    )

    # Load embedding model
    model = load_embedding_model()

    queries = [
        "What are the limitations of generative AI?",
        "What is generative AI?",
        "What are the opportunities and risks of generative AI?",
        "How does generative AI differ from traditional AI?"
    ]

    for number, query in enumerate(queries, start=1):

        print("\n" + "=" * 70)
        print(f"QUERY {number}")
        print("=" * 70)

        print("Question:", query)

        # BM25 results
        bm25_results = search_keyword_chunks(
            query,
            bm25,
            chunks,
            top_k=20
        )

        # Semantic results
        semantic_results = search_similar_chunks(
            query,
            model,
            index,
            metadata,
            top_k=20,
            context_window=0
        )

        display_results(
            "BM25 TOP 20",
            bm25_results,
            "bm25_score"
        )

        display_results(
            "SEMANTIC TOP 20",
            semantic_results,
            "similarity_score"
        )

    print("\n" + "=" * 70)
    print("DIAGNOSTIC TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
