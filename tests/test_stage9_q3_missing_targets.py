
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


QUERIES = [
    "What are the limitations of generative AI?",
    "What problems and weaknesses do generative AI systems have?",
    "Why can generative AI produce incorrect or unreliable outputs?",
    "What technical and practical challenges affect generative AI?"
]


def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)["chunks"]


def chunk_key(result):

    return (
        int(result["page_number"]),
        int(result["chunk_number"])
    )


def unique_results(results):

    unique = {}

    for result in results:

        key = result["chunk_id"]

        if key not in unique:
            unique[key] = result

    return list(unique.values())


def main():

    print("=" * 95)
    print("STAGE 9 - Q3 MISSING TARGET DIAGNOSTIC")
    print("=" * 95)

    question_name = "Q3 - Limitations of generative AI"

    targets = EVALUATION_TARGETS[question_name]

    chunks = load_chunks()

    print("\nTotal chunks:", len(chunks))

    bm25 = build_bm25_index(chunks)

    index, metadata = load_search_resources(
        str(INDEX_PATH),
        str(METADATA_PATH)
    )

    model = load_embedding_model()

    all_candidates = []

    for number, query in enumerate(QUERIES, start=1):

        print("\n" + "-" * 90)
        print(f"QUERY {number}: {query}")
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

        combined = unique_results(
            bm25_results + semantic_results
        )

        all_candidates.extend(combined)

        print("BM25 candidates:", len(bm25_results))
        print("Semantic candidates:", len(semantic_results))
        print("Unique candidates:", len(combined))

        found = {
            chunk_key(result)
            for result in combined
        }

        for target, label in targets.items():

            if target in found:

                print(
                    f"FOUND | Page {target[0]} "
                    f"| Chunk {target[1]} "
                    f"| Label {label}"
                )

    # -----------------------------------------------------
    # COMBINED CANDIDATE POOL
    # -----------------------------------------------------

    candidates = unique_results(all_candidates)

    candidate_keys = {
        chunk_key(candidate)
        for candidate in candidates
    }

    relevant_targets = {
        key: label
        for key, label in targets.items()
        if label >= 1
    }

    found_targets = {
        key: label
        for key, label in relevant_targets.items()
        if key in candidate_keys
    }

    missing_targets = {
        key: label
        for key, label in relevant_targets.items()
        if key not in candidate_keys
    }

    print("\n" + "=" * 95)
    print("Q3 COMBINED COVERAGE")
    print("=" * 95)

    print("Unique candidates:", len(candidates))
    print("Relevant targets:", len(relevant_targets))
    print("Found targets:", len(found_targets))
    print("Missing targets:", len(missing_targets))

    coverage = (
        len(found_targets) / len(relevant_targets)
        if relevant_targets
        else 0.0
    )

    print(f"Candidate coverage: {coverage:.4f}")

    print("\n" + "-" * 90)
    print("MISSING TARGET DETAILS")
    print("-" * 90)

    chunk_lookup = {
        chunk_key(chunk): chunk
        for chunk in chunks
    }

    for key, label in missing_targets.items():

        chunk = chunk_lookup.get(key)

        print(
            f"\nPage {key[0]} | Chunk {key[1]} "
            f"| Label {label}"
        )

        if chunk:
            print("Text:", chunk["text"])

    print("\n" + "=" * 95)
    print("Q3 DIAGNOSTIC COMPLETED")
    print("=" * 95)


if __name__ == "__main__":
    main()
