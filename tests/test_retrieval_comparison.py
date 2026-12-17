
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


def main():

    # --------------------------------------------------
    # STEP 1: LOAD DOCUMENT CHUNKS
    # --------------------------------------------------

    metadata_path = Path(
        "data/processed/chunk_metadata.json"
    )

    with open(metadata_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Total chunks:", len(chunks))

    # --------------------------------------------------
    # STEP 2: LOAD BM25 INDEX
    # --------------------------------------------------

    bm25 = build_bm25_index(chunks)

    print("BM25 index loaded successfully!")

    # --------------------------------------------------
    # STEP 3: LOAD SEMANTIC SEARCH RESOURCES
    # --------------------------------------------------

    index, metadata = load_search_resources(
        "data/processed/faiss_index.bin",
        "data/processed/chunk_metadata.json"
    )

    model = load_embedding_model()

    print("Semantic search resources loaded!")

    # --------------------------------------------------
    # STEP 4: DEFINE QUERY
    # --------------------------------------------------

    query = "What are the limitations of generative AI?"

    print("\nQUERY:")
    print(query)

    # --------------------------------------------------
    # STEP 5: BM25 KEYWORD SEARCH
    # --------------------------------------------------

    bm25_results = search_keyword_chunks(
        query=query,
        bm25=bm25,
        chunks=chunks,
        top_k=5
    )

    print("\n" + "=" * 65)
    print("BM25 KEYWORD SEARCH RESULTS")
    print("=" * 65)

    for result in bm25_results:

        print(
            f"\nRank: {result['rank']} | "
            f"Score: {result['bm25_score']:.4f}"
        )

        print("Page:", result["page_number"])
        print("Chunk:", result["chunk_number"])
        print("Text:", result["text"][:250])

    # --------------------------------------------------
    # STEP 6: SEMANTIC SEARCH
    # --------------------------------------------------

    semantic_results = search_similar_chunks(
        query=query,
        model=model,
        index=index,
        metadata=metadata,
        top_k=5,
        context_window=0
    )

    print("\n" + "=" * 65)
    print("SEMANTIC SEARCH RESULTS")
    print("=" * 65)

    for result in semantic_results:

        print(
            f"\nRank: {result['rank']} | "
            f"Score: {result['similarity_score']:.4f}"
        )

        print("Page:", result["page_number"])
        print("Chunk:", result["chunk_number"])
        print("Text:", result["text"][:250])

    # --------------------------------------------------
    # STEP 7: COMPARE RETRIEVED CHUNKS
    # --------------------------------------------------

    bm25_chunk_ids = {
        result["chunk_id"] for result in bm25_results
    }

    semantic_chunk_ids = {
        result["chunk_id"] for result in semantic_results
    }

    common_chunks = bm25_chunk_ids.intersection(
        semantic_chunk_ids
    )

    print("\n" + "=" * 65)
    print("RETRIEVAL COMPARISON")
    print("=" * 65)

    print("BM25 results:", len(bm25_results))
    print("Semantic results:", len(semantic_results))
    print("Common chunks:", len(common_chunks))

    print("\nCommon chunk IDs:")

    for chunk_id in sorted(common_chunks):
        print(chunk_id)

    print("\nComparison completed successfully!")


if __name__ == "__main__":
    main()
