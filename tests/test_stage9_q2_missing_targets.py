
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

from tests.test_stage9_relevance_labels import EVALUATION_TARGETS


ROOT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"
INDEX_PATH = ROOT_DIR / "data" / "processed" / "faiss_index.bin"
METADATA_PATH = ROOT_DIR / "data" / "processed" / "chunk_metadata.json"


QUERY_VARIATIONS = [
    "What are the opportunities and risks of generative AI?",
    "What business opportunities can generative AI provide?",
    "What risks does generative AI create for society and organizations?",
    "How can generative AI affect businesses, workers, and society?"
]


def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = data["chunks"]

    print("Total chunks:", len(chunks))

    return chunks


def get_chunk_key(result):

    return (
        int(result["page_number"]),
        int(result["chunk_number"])
    )


def main():

    print("=" * 90)
    print("STAGE 9 - Q2 MISSING TARGET DIAGNOSTIC")
    print("=" * 90)

    chunks = load_chunks()

    targets = EVALUATION_TARGETS[
        "Q2 - Opportunities and risks"
    ]

    print("\nBuilding BM25 index...")
    bm25 = build_bm25_index(chunks)

    print("\nLoading semantic resources...")
    index, metadata = load_search_resources(
        str(INDEX_PATH),
        str(METADATA_PATH)
    )

    print("\nLoading embedding model...")
    model = load_embedding_model()

    # Store the retrieval results separately for each query.
    retrieved_by_query = {}

    # Store the union of all retrieved passage keys.
    all_retrieved = set()

    for query_number, query in enumerate(
        QUERY_VARIATIONS,
        start=1
    ):

        print("\n" + "-" * 90)
        print(f"QUERY {query_number}: {query}")
        print("-" * 90)

        bm25_results = search_keyword_chunks(
            query,
            bm25,
            chunks,
            top_k=40
        )

        semantic_results = search_similar_chunks(
            query,
            model,
            index,
            metadata,
            top_k=40,
            context_window=0
        )

        bm25_keys = {
            get_chunk_key(result)
            for result in bm25_results
        }

        semantic_keys = {
            get_chunk_key(result)
            for result in semantic_results
        }

        combined_keys = bm25_keys.union(semantic_keys)

        retrieved_by_query[query_number] = combined_keys

        all_retrieved.update(combined_keys)

        print("BM25 candidates:", len(bm25_keys))
        print("Semantic candidates:", len(semantic_keys))
        print("Combined unique candidates:", len(combined_keys))

        print("\nRelevant targets found:")

        for key, label in targets.items():

            if key in combined_keys:
                print(
                    f"FOUND   | Page {key[0]} "
                    f"| Chunk {key[1]} | Label {label}"
                )

    # -------------------------------------------------
    # FINAL TARGET COVERAGE
    # -------------------------------------------------

    print("\n" + "=" * 90)
    print("FINAL Q2 TARGET COVERAGE")
    print("=" * 90)

    found = []
    missing = []

    for key, label in targets.items():

        if key in all_retrieved:
            found.append((key, label))
            status = "FOUND"
        else:
            missing.append((key, label))
            status = "MISSING"

        print(
            f"{status:8} | Page {key[0]:2} "
            f"| Chunk {key[1]:2} | Label {label}"
        )

    total = len(targets)

    print("\nTotal relevant targets:", total)
    print("Found targets:", len(found))
    print("Missing targets:", len(missing))

    coverage = len(found) / total if total else 0

    print(f"Candidate coverage: {coverage:.4f}")

    # -------------------------------------------------
    # QUERY-WISE MISSING TARGET ANALYSIS
    # -------------------------------------------------

    print("\n" + "=" * 90)
    print("MISSING TARGETS BY QUERY")
    print("=" * 90)

    for query_number, retrieved in retrieved_by_query.items():

        missing_for_query = [
            key for key in targets
            if key not in retrieved
        ]

        print(f"\nQuery {query_number}")
        print("Missing passages:", len(missing_for_query))

        for key in missing_for_query:
            print(f"Page {key[0]} | Chunk {key[1]}")

    # -------------------------------------------------
    # DISPLAY MISSING PASSAGE TEXT
    # -------------------------------------------------

    print("\n" + "=" * 90)
    print("MISSING TARGET PASSAGE TEXT")
    print("=" * 90)

    chunk_lookup = {
        (
            int(chunk["page_number"]),
            int(chunk["chunk_number"])
        ): chunk
        for chunk in chunks
    }

    for key, label in missing:

        chunk = chunk_lookup.get(key)

        print("\n" + "-" * 90)
        print(
            f"Page {key[0]} | Chunk {key[1]} "
            f"| Label {label}"
        )

        if chunk:
            print(chunk["text"])
        else:
            print("Passage not found in chunks.json!")

    print("\n" + "=" * 90)
    print("Q2 DIAGNOSTIC COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
