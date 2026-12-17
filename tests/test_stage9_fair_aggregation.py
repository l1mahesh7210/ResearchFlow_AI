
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

from src.cross_encoder_reranker import load_cross_encoder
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
# CONTROLLED EXPERIMENT SETTINGS
# =========================================================

TOP_K = 5
CANDIDATE_K = 40
FIXED_SCORING_QUERY_COUNT = 4
TOP_N_FOR_AGGREGATION = 3


# =========================================================
# EVALUATION QUESTIONS
# =========================================================

# Use the same question definitions as the original evaluation.
# All variations are used for candidate generation.
# Exactly the first four variations are used for scoring.

QUESTIONS = {

    "Q1 - Definition of generative AI": {
        "variations": [
            "What is generative AI?",
            "How do generative AI systems create new content?",
            "What are generative models and what do they produce?",
            "Explain the definition and purpose of generative artificial intelligence."
        ]
    },

    "Q2 - Opportunities and risks": {
        "variations": [
            "What are the opportunities and risks of generative AI?",
            "What business opportunities can generative AI provide?",
            "What risks does generative AI create for society and organizations?",
            "How can generative AI affect businesses, workers, and society?",
            "What biases and fairness problems can generative AI models inherit from training data and alignment?",
            "How can generative AI reproduce copyrighted material or create trademark infringement?",
            "How can generative AI improve organizational knowledge discovery, knowledge sharing, and personalized knowledge delivery?",
            "What API management, privacy, security, and confidentiality risks arise when integrating generative AI into enterprise IT?"
        ]
    },

    "Q3 - Limitations of generative AI": {
        "variations": [
            "What are the limitations of generative AI?",
            "What problems and weaknesses do generative AI systems have?",
            "Why can generative AI produce incorrect or unreliable outputs?",
            "What technical and practical challenges affect generative AI?",
            "How do biased training datasets and alignment processes create harmful biases, stereotypes, and toxic outputs in generative AI?",
            "What challenges arise when customizing generative AI for specialized tasks, protecting proprietary data, and designing safe prompt engineering?"
        ]
    },

    "Q4 - Generative AI vs traditional AI": {
        "variations": [
            "What is the difference between generative AI and traditional AI?",
            "How does generative AI differ from analytic AI?",
            "What is the difference between decision-making AI and content-creation AI?",
            "Compare traditional AI decision-making tasks with generative AI content creation tasks.",
            "What tasks can analytic AI and generative AI perform?"
        ]
    }
}


# =========================================================
# LOAD DATA
# =========================================================

def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = data["chunks"]

    print("Total chunks loaded:", len(chunks))

    return chunks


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
# METRICS
# =========================================================

def calculate_metrics(results, targets):

    relevant_targets = {
        key
        for key, label in targets.items()
        if label >= 1
    }

    ranked_results = unique_results(results)[:TOP_K]

    retrieved_keys = [
        chunk_key(result)
        for result in ranked_results
    ]

    relevant_found = [
        key
        for key in retrieved_keys
        if key in relevant_targets
    ]

    precision = len(relevant_found) / TOP_K

    recall = (
        len(set(relevant_found)) / len(relevant_targets)
        if relevant_targets
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, key in enumerate(retrieved_keys, start=1):

        if key in relevant_targets:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank
    }


def calculate_coverage(candidates, targets):

    relevant_targets = {
        key
        for key, label in targets.items()
        if label >= 1
    }

    candidate_keys = {
        chunk_key(candidate)
        for candidate in candidates
    }

    found = relevant_targets.intersection(candidate_keys)

    return (
        len(found) / len(relevant_targets)
        if relevant_targets
        else 0.0
    )


# =========================================================
# CANDIDATE GENERATION
# =========================================================

def generate_candidate_pool(
    query_variations,
    bm25,
    chunks,
    embedding_model,
    index,
    metadata
):

    all_candidates = []

    print("\nGenerating candidates using ALL query variations...")

    for query_number, query in enumerate(
        query_variations,
        start=1
    ):

        print(
            f"Retrieving query {query_number}/"
            f"{len(query_variations)}"
        )

        keyword_candidates = search_keyword_chunks(
            query,
            bm25,
            chunks,
            top_k=CANDIDATE_K
        )

        semantic_candidates = search_similar_chunks(
            query,
            embedding_model,
            index,
            metadata,
            top_k=CANDIDATE_K,
            context_window=0
        )

        all_candidates.extend(keyword_candidates)
        all_candidates.extend(semantic_candidates)

    candidates = unique_results(all_candidates)

    return candidates


# =========================================================
# CROSS-ENCODER SCORING
# =========================================================

def generate_score_matrix(
    candidates,
    scoring_queries,
    reranker
):

    score_matrix = []

    for query_number, query in enumerate(
        scoring_queries,
        start=1
    ):

        print(
            f"Scoring query {query_number}/"
            f"{FIXED_SCORING_QUERY_COUNT}"
        )

        pairs = [
            [query, candidate["text"]]
            for candidate in candidates
        ]

        scores = reranker.predict(pairs)

        score_matrix.append([
            float(score)
            for score in scores
        ])

    return score_matrix


# =========================================================
# RANKING
# =========================================================

def rank_by_scores(candidates, scores):

    ranked = []

    for candidate, score in zip(candidates, scores):

        result = candidate.copy()

        result["evaluation_score"] = float(score)

        ranked.append(result)

    ranked.sort(
        key=lambda item: item["evaluation_score"],
        reverse=True
    )

    return ranked[:TOP_K]


# =========================================================
# AGGREGATION METHODS
# =========================================================

def calculate_aggregation_scores(score_matrix):

    maximum_scores = []
    average_scores = []
    top3_average_scores = []

    for scores in zip(*score_matrix):

        scores = list(scores)

        # Method 1: Maximum score

        maximum_scores.append(
            max(scores)
        )

        # Method 2: Average score

        average_scores.append(
            sum(scores) / len(scores)
        )

        # Method 3: Average of the three highest scores

        best_three = sorted(
            scores,
            reverse=True
        )[:TOP_N_FOR_AGGREGATION]

        top3_average_scores.append(
            sum(best_three) / len(best_three)
        )

    return {
        "Maximum Score": maximum_scores,
        "Average Score": average_scores,
        "Top-3 Average": top3_average_scores
    }


# =========================================================
# DISPLAY
# =========================================================

def print_metrics(name, metrics):

    print(f"\n{name}")

    print(
        f"Precision@5 : {metrics['precision']:.4f}"
    )

    print(
        f"Recall@5    : {metrics['recall']:.4f}"
    )

    print(
        f"MRR         : {metrics['mrr']:.4f}"
    )


def print_top_results(title, results):

    print("\n" + title)

    for rank, result in enumerate(results, start=1):

        print(
            f"Rank {rank} | "
            f"Page {result['page_number']} | "
            f"Chunk {result['chunk_number']} | "
            f"Score {result['evaluation_score']:.4f}"
        )


def print_final_table(all_metrics):

    print("\n" + "=" * 110)
    print("FAIR AGGREGATION - FINAL AVERAGE METRICS")
    print("=" * 110)

    print(
        f"{'Method':<25}"
        f"{'Precision@5':>18}"
        f"{'Recall@5':>18}"
        f"{'MRR':>18}"
    )

    print("-" * 110)

    for method, values in all_metrics.items():

        count = len(values)

        if count == 0:
            continue

        precision = sum(
            item["precision"] for item in values
        ) / count

        recall = sum(
            item["recall"] for item in values
        ) / count

        mrr = sum(
            item["mrr"] for item in values
        ) / count

        print(
            f"{method:<25}"
            f"{precision:>18.4f}"
            f"{recall:>18.4f}"
            f"{mrr:>18.4f}"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 110)
    print("STAGE 9 - FAIR CROSS-ENCODER AGGREGATION EVALUATION")
    print("=" * 110)

    print(
        "\nCandidate generation: ALL available query variations"
    )

    print(
        "Cross-Encoder scoring queries per question:",
        FIXED_SCORING_QUERY_COUNT
    )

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

    embedding_model = load_embedding_model()

    print("\nLoading Cross-Encoder...")

    reranker = load_cross_encoder()

    print("\nAll resources loaded successfully.")

    # -----------------------------------------------------
    # METRIC STORAGE
    # -----------------------------------------------------

    methods = {
        "Maximum Score": [],
        "Average Score": [],
        "Top-3 Average": []
    }

    coverage_results = []

    # -----------------------------------------------------
    # QUESTION EVALUATION
    # -----------------------------------------------------

    for question_name, question_data in QUESTIONS.items():

        print("\n\n" + "=" * 110)
        print(question_name)
        print("=" * 110)

        query_variations = question_data["variations"]

        targets = EVALUATION_TARGETS[question_name]

        # All questions must have at least four variations.

        if len(query_variations) < FIXED_SCORING_QUERY_COUNT:

            raise ValueError(
                f"{question_name} has fewer than "
                f"{FIXED_SCORING_QUERY_COUNT} query variations."
            )

        # -------------------------------------------------
        # 1. CANDIDATE GENERATION
        # -------------------------------------------------

        candidates = generate_candidate_pool(
            query_variations,
            bm25,
            chunks,
            embedding_model,
            index,
            metadata
        )

        print(
            "\nTotal unique candidates:",
            len(candidates)
        )

        coverage = calculate_coverage(
            candidates,
            targets
        )

        coverage_results.append(coverage)

        print(
            f"Candidate coverage: {coverage:.4f}"
        )

        # -------------------------------------------------
        # 2. FIXED SCORING QUERY SELECTION
        # -------------------------------------------------

        scoring_queries = query_variations[
            :FIXED_SCORING_QUERY_COUNT
        ]

        print(
            "\nNumber of scoring queries:",
            len(scoring_queries)
        )

        for number, query in enumerate(
            scoring_queries,
            start=1
        ):

            print(f"Scoring query {number}: {query}")

        # -------------------------------------------------
        # 3. CROSS-ENCODER SCORE MATRIX
        # -------------------------------------------------

        score_matrix = generate_score_matrix(
            candidates,
            scoring_queries,
            reranker
        )

        if len(score_matrix) != FIXED_SCORING_QUERY_COUNT:

            raise RuntimeError(
                "Unexpected number of scoring queries."
            )

        # -------------------------------------------------
        # 4. CALCULATE AGGREGATION SCORES
        # -------------------------------------------------

        aggregation_scores = calculate_aggregation_scores(
            score_matrix
        )

        # -------------------------------------------------
        # 5. EVALUATE EACH METHOD
        # -------------------------------------------------

        for method_name, scores in aggregation_scores.items():

            ranked_results = rank_by_scores(
                candidates,
                scores
            )

            metrics = calculate_metrics(
                ranked_results,
                targets
            )

            methods[method_name].append(metrics)

            print_metrics(
                f"Cross-Encoder - {method_name}",
                metrics
            )

            print_top_results(
                f"Top 5 - {method_name}",
                ranked_results
            )

    # =====================================================
    # FINAL RESULTS
    # =====================================================

    print_final_table(methods)

    average_coverage = (
        sum(coverage_results) / len(coverage_results)
        if coverage_results
        else 0.0
    )

    print(
        "\nAverage candidate coverage:",
        round(average_coverage, 4)
    )

    print("\nScoring query count was fixed at:")

    print(FIXED_SCORING_QUERY_COUNT)

    print("\n" + "=" * 110)
    print("FAIR AGGREGATION EVALUATION COMPLETED")
    print("=" * 110)


if __name__ == "__main__":

    main()
