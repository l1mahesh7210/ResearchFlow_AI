
import json
from pathlib import Path

from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)


def main():

    metadata_path = Path("data/processed/chunk_metadata.json")

    with open(metadata_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("Chunks loaded:", len(chunks))

    bm25 = build_bm25_index(chunks)

    print("BM25 index created successfully!")

    query = "What are the limitations of generative AI?"

    print("\nQUERY:")
    print(query)

    results = search_keyword_chunks(
        query=query,
        bm25=bm25,
        chunks=chunks,
        top_k=5
    )

    print("\nBM25 SEARCH RESULTS")
    print("=" * 60)

    for result in results:

        print("\nRank:", result["rank"])
        print("BM25 Score:", round(result["bm25_score"], 4))
        print("Page:", result["page_number"])
        print("Chunk:", result["chunk_number"])

        print("\nText preview:")
        print(result["text"][:400])

        print("-" * 60)


if __name__ == "__main__":
    main()
