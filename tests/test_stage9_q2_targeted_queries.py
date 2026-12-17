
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


# Original queries plus four targeted queries.
QUERY_VARIATIONS = [
    "What are the opportunities and risks of generative AI?",
    "What business opportunities can generative AI provide?",
    "What risks does generative AI create for society and organizations?",
    "How can generative AI affect businesses, workers, and society?",

    # Targeted query 5: Bias and fairness
    "What biases and fairness problems can generative AI models inherit from training data and alignment?",

    # Targeted query 6: Copyright and trademarks
    "How can generative AI reproduce copyrighted material or create trademark infringement?",

    # Targeted query 7: Knowledge management opportunities
    "How can generative AI improve organizational knowledge discovery, knowledge sharing, and personalized knowledge delivery?",

    # Targeted query 8: API management and security
    "What API management, privacy, security, and confidentiality risks arise when integrating generative AI into enterprise IT?"
]


def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["chunks"]


def get_chunk_key(result):

    return (
        int(result["page_number"]),
        int(result["chunk_number"])
    )


def main():

    print("=" * 95)
    print("STAGE 9 - Q2 TARGETED QUERY EXPERIMENT")
    print("=" * 95)

    chunks = load_chunks()

    targets = EVALUATION_TARGETS[
        "Q2 - Opportunities and risks"
    ]

    bm25 = build_bm25_index(chunks)

    index, metadata = load_search_resources(
        str(INDEX_PATH),
        str(METADATA_PATH)
    )

    model = load_embedding_model()

    baseline_candidates = set()
    expanded_candidates = set()

    query_results = {}

    for query_number, query in enumerate(
        QUERY_VARIATIONS,
        start=1
    ):

        print("\n" + "-" * 95)
        print(f"QUERY {query_number}: {query}")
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

        bm25_keys = {
            get_chunk_key(result)
            for result in bm25_results
        }

        semantic_keys = {
            get_chunk_key(result)
            for result in semantic_results
        }

        combined = bm25_keys.union(semantic_keys)

        query_results[query_number] = combined

        expanded_candidates.update(combined)

        if query_number <= 4:
            baseline_candidates.update(combined)

        print("BM25 candidates:", len(bm25_keys))
        print("Semantic candidates:", len(semantic_keys))
        print("Unique candidates:", len(combined))

        found_targets = [
            key for key in targets
            if key in combined
        ]

        print("Relevant targets found:", len(found_targets))

        for key in found_targets:
            print(
                f"FOUND | Page {key[0]} "
                f"| Chunk {key[1]} "
                f"| Label {targets[key]}"
            )

    # -------------------------------------------------
    # BASELINE VS EXPANDED COVERAGE
    # -------------------------------------------------

    print("\n" + "=" * 95)
    print("BASELINE VS TARGETED QUERY COVERAGE")
    print("=" * 95)

    baseline_found = {
        key for key in targets
        if key in baseline_candidates
    }

    expanded_found = {
        key for key in targets
        if key in expanded_candidates
    }

    missing_after_expansion = [
        key for key in targets
        if key not in expanded_candidates
    ]

    baseline_coverage = len(baseline_found) / len(targets)
    expanded_coverage = len(expanded_found) / len(targets)

    print(
        f"Original four queries: "
        f"{len(baseline_found)}/{len(targets)} "
        f"({baseline_coverage:.2%})"
    )

    print(
        f"All eight queries: "
        f"{len(expanded_found)}/{len(targets)} "
        f"({expanded_coverage:.2%})"
    )

    print(
        "Additional targets found:",
        len(expanded_found - baseline_found)
    )

    print(
        "Total unique candidate passages:",
        len(expanded_candidates)
    )

    print("\n" + "-" * 95)
    print("TARGET-BY-TARGET RESULTS")
    print("-" * 95)

    for key, label in targets.items():

        if key in baseline_candidates:
            baseline_status = "FOUND"
        else:
            baseline_status = "MISSING"

        if key in expanded_candidates:
            expanded_status = "FOUND"
        else:
            expanded_status = "MISSING"

        print(
            f"Page {key[0]:2} | Chunk {key[1]:2} "
            f"| Label {label} "
            f"| Original: {baseline_status:7} "
            f"| Expanded: {expanded_status}"
        )

    # -------------------------------------------------
    # WHICH TARGETED QUERY FOUND EACH PASSAGE?
    # -------------------------------------------------

    print("\n" + "=" * 95)
    print("TARGETED QUERY CONTRIBUTIONS")
    print("=" * 95)

    for key, label in targets.items():

        print(
            f"\nPage {key[0]} | Chunk {key[1]} "
            f"| Label {label}"
        )

        for query_number in range(5, 9):

            if key in query_results[query_number]:
                print(
                    f"  Found by Query {query_number}: "
                    f"{QUERY_VARIATIONS[query_number - 1]}"
                )

    print("\n" + "=" * 95)
    print("Q2 TARGETED QUERY EXPERIMENT COMPLETED")
    print("=" * 95)


if __name__ == "__main__":
    main()
