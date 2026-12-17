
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


QUERIES = [
    "How does generative AI differ from analytic AI?",

    "What is the difference between decision-making AI "
    "and content-creation AI?",

    "Compare traditional AI decision-making tasks with "
    "generative AI content creation tasks.",

    "What tasks can analytic AI and generative AI perform?"
]

TARGET_PAGE = 6
TARGET_CHUNK = 8
TOP_K = 40


def load_chunks():
    path = Path("data/processed/chunks.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["chunks"]


def main():

    print("=" * 75)
    print("Q4 QUERY VARIATION RETRIEVAL TEST")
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

    target = next(
        chunk for chunk in metadata
        if chunk["page_number"] == TARGET_PAGE
        and chunk["chunk_number"] == TARGET_CHUNK
    )

    target_id = target["chunk_id"]

    print("\nTarget:", target_id)
    print(target["text"])

    for query_number, query in enumerate(QUERIES, start=1):

        print("\n" + "=" * 75)
        print(f"QUERY {query_number}: {query}")
        print("=" * 75)

        bm25_results = search_keyword_chunks(
            query=query,
            bm25=bm25,
            chunks=chunks,
            top_k=TOP_K
        )

        semantic_results = search_similar_chunks(
            query=query,
            model=embedding_model,
            index=index,
            metadata=metadata,
            top_k=TOP_K,
            context_window=0
        )

        bm25_ids = [
            result["chunk_id"]
            for result in bm25_results
        ]

        semantic_ids = [
            result["chunk_id"]
            for result in semantic_results
        ]

        print("\nBM25")
        print("Target found:", target_id in bm25_ids)

        if target_id in bm25_ids:
            print(
                "Target rank:",
                bm25_ids.index(target_id) + 1
            )

        print("\nSEMANTIC SEARCH")
        print("Target found:", target_id in semantic_ids)

        if target_id in semantic_ids:
            print(
                "Target rank:",
                semantic_ids.index(target_id) + 1
            )

        print("\nTOP 5 SEMANTIC RESULTS")

        for result in semantic_results[:5]:

            print(
                f"Page {result['page_number']} | "
                f"Chunk {result['chunk_number']} | "
                f"Score: {result['similarity_score']:.4f}"
            )

    print("\n" + "=" * 75)
    print("QUERY VARIATION TEST COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
