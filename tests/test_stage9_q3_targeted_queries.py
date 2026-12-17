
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


# =========================================================
# PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"
INDEX_PATH = ROOT_DIR / "data" / "processed" / "faiss_index.bin"
METADATA_PATH = ROOT_DIR / "data" / "processed" / "chunk_metadata.json"


# =========================================================
# ORIGINAL AND TARGETED QUERIES
# =========================================================

QUERIES = [

    # Original queries

    "What are the limitations of generative AI?",

    "What problems and weaknesses do generative AI systems have?",

    "Why can generative AI produce incorrect or unreliable outputs?",

    "What technical and practical challenges affect generative AI?",


    # Targeted query 5: Bias and training data

    "How do biased training datasets and alignment processes create harmful biases, stereotypes, and toxic outputs in generative AI?",


    # Targeted query 6: Customization and data safety

    "What challenges arise when customizing generative AI for specialized tasks, protecting proprietary data, and designing safe prompt engineering?"
]


# =========================================================
# CHUNK IDENTIFICATION
# =========================================================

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


# =========================================================
# LOAD DATA
# =========================================================

def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:

        data = json.load(file)

    chunks = data["chunks"]

    print("Total chunks:", len(chunks))

    return chunks


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 95)
    print("STAGE 9 - Q3 TARGETED QUERY EXPERIMENT")
    print("=" * 95)

    question_name = "Q3 - Limitations of generative AI"

    targets = EVALUATION_TARGETS[question_name]

    relevant_targets = {
        key: label
        for key, label in targets.items()
        if label >= 1
    }

    # -----------------------------------------------------
    # LOAD RESOURCES
    # -----------------------------------------------------

    chunks = load_chunks()

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("\nLoading semantic search resources...")

    index, metadata = load_search_resources(
        str(INDEX_PATH),
        str(METADATA_PATH)
    )

    print("\nLoading embedding model...")

    model = load_embedding_model()

    # -----------------------------------------------------
    # RETRIEVE CANDIDATES FOR EACH QUERY
    # -----------------------------------------------------

    all_candidates = []

    query_results = []

    for number, query in enumerate(QUERIES, start=1):

        print("\n" + "-" * 95)
        print(f"QUERY {number}: {query}")
        print("-" * 95)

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

        found_keys = {
            chunk_key(result)
            for result in combined
        }

        query_results.append({
            "query_number": number,
            "query": query,
            "found_keys": found_keys
        })

        print("BM25 candidates:", len(bm25_results))

        print("Semantic candidates:", len(semantic_results))

        print("Unique candidates:", len(combined))

        found_count = sum(
            1
            for target in relevant_targets
            if target in found_keys
        )

        print(
            f"Relevant targets found: {found_count}"
        )

        for target, label in relevant_targets.items():

            if target in found_keys:

                print(
                    f"FOUND | Page {target[0]} "
                    f"| Chunk {target[1]} "
                    f"| Label {label}"
                )

    # -----------------------------------------------------
    # BASELINE COVERAGE
    # -----------------------------------------------------

    baseline_candidates = unique_results(
        all_candidates[:0]
    )

    # Reconstruct original four-query candidate pool.
    # Original query results are stored in query_results,
    # and the first four queries are the baseline.

    original_candidates = []

    for number, query in enumerate(QUERIES[:4], start=1):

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

        original_candidates.extend(bm25_results)

        original_candidates.extend(semantic_results)

    baseline_candidates = unique_results(original_candidates)

    expanded_candidates = unique_results(all_candidates)

    baseline_keys = {
        chunk_key(result)
        for result in baseline_candidates
    }

    expanded_keys = {
        chunk_key(result)
        for result in expanded_candidates
    }

    baseline_found = {
        target
        for target in relevant_targets
        if target in baseline_keys
    }

    expanded_found = {
        target
        for target in relevant_targets
        if target in expanded_keys
    }

    # -----------------------------------------------------
    # COVERAGE COMPARISON
    # -----------------------------------------------------

    baseline_coverage = (
        len(baseline_found) / len(relevant_targets)
    )

    expanded_coverage = (
        len(expanded_found) / len(relevant_targets)
    )

    print("\n" + "=" * 95)
    print("BASELINE VS TARGETED QUERY COVERAGE")
    print("=" * 95)

    print(
        f"Original four queries: "
        f"{len(baseline_found)}/{len(relevant_targets)} "
        f"({baseline_coverage:.2%})"
    )

    print(
        f"All six queries: "
        f"{len(expanded_found)}/{len(relevant_targets)} "
        f"({expanded_coverage:.2%})"
    )

    print(
        "Additional targets found:",
        len(expanded_found - baseline_found)
    )

    print(
        "Original unique candidates:",
        len(baseline_candidates)
    )

    print(
        "Expanded unique candidates:",
        len(expanded_candidates)
    )

    # -----------------------------------------------------
    # TARGET-BY-TARGET RESULTS
    # -----------------------------------------------------

    print("\n" + "-" * 95)
    print("TARGET-BY-TARGET RESULTS")
    print("-" * 95)

    for target, label in relevant_targets.items():

        original_status = (
            "FOUND"
            if target in baseline_keys
            else "MISSING"
        )

        expanded_status = (
            "FOUND"
            if target in expanded_keys
            else "MISSING"
        )

        print(
            f"Page {target[0]:2d} | "
            f"Chunk {target[1]:2d} | "
            f"Label {label} | "
            f"Original: {original_status:<7} | "
            f"Expanded: {expanded_status}"
        )

    # -----------------------------------------------------
    # TARGETED QUERY CONTRIBUTIONS
    # -----------------------------------------------------

    print("\n" + "-" * 95)
    print("TARGETED QUERY CONTRIBUTIONS")
    print("-" * 95)

    for target, label in relevant_targets.items():

        print(
            f"\nPage {target[0]} | "
            f"Chunk {target[1]} | "
            f"Label {label}"
        )

        contributors = []

        for result in query_results:

            if target in result["found_keys"]:

                contributors.append(result)

        if not contributors:

            print("  Not found by any query.")

        for contributor in contributors:

            print(
                f"  Found by Query "
                f"{contributor['query_number']}: "
                f"{contributor['query']}"
            )

    # -----------------------------------------------------
    # FINAL RESULT
    # -----------------------------------------------------

    print("\n" + "=" * 95)

    if expanded_coverage == 1.0:

        print("Q3 TARGETED QUERY COVERAGE: 100%")

    else:

        print("Q3 TARGETED QUERY COVERAGE NEEDS IMPROVEMENT")

    print("=" * 95)


if __name__ == "__main__":

    main()
