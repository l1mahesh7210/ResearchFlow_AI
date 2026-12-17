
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

from src.hybrid_search import reciprocal_rank_fusion

from src.embedding_generator import load_embedding_model
from src.cross_encoder_reranker import load_cross_encoder

from tests.test_stage9_relevance_labels import EVALUATION_TARGETS


# =========================================================
# PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"
INDEX_PATH = ROOT_DIR / "data" / "processed" / "faiss_index.bin"
METADATA_PATH = ROOT_DIR / "data" / "processed" / "chunk_metadata.json"


# =========================================================
# EVALUATION QUESTIONS
# =========================================================

QUESTIONS = {

    "Q1 - Definition of generative AI": {
        "original": "What is generative AI?",

        "variations": [
            "What is generative AI?",
            "How do generative AI systems create new content?",
            "What are generative models and what do they produce?",
            "Explain the definition and purpose of generative artificial intelligence."
        ]
    },

    "Q2 - Opportunities and risks": {
        "original": "What are the opportunities and risks of generative AI?",

        "variations": [
            # Original four queries

            "What are the opportunities and risks of generative AI?",

            "What business opportunities can generative AI provide?",

            "What risks does generative AI create for society and organizations?",

            "How can generative AI affect businesses, workers, and society?",

            # Targeted query 5: Bias and fairness

            "What biases and fairness problems can generative AI models inherit from training data and alignment?",

            # Targeted query 6: Copyright and trademark

            "How can generative AI reproduce copyrighted material or create trademark infringement?",

            # Targeted query 7: Knowledge management

            "How can generative AI improve organizational knowledge discovery, knowledge sharing, and personalized knowledge delivery?",

            # Targeted query 8: API management and security

            "What API management, privacy, security, and confidentiality risks arise when integrating generative AI into enterprise IT?"
        ]
    },

    "Q3 - Limitations of generative AI": {
        "original": "What are the limitations of generative AI?",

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
        "original": "What is the difference between generative AI and traditional AI?",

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
# RELEVANCE METRICS
# =========================================================

def calculate_metrics(results, targets, top_k=5):

    relevant_targets = {
        key
        for key, label in targets.items()
        if label >= 1
    }

    ranked_results = unique_results(results)[:top_k]

    retrieved_keys = [
        chunk_key(result)
        for result in ranked_results
    ]

    relevant_found = [
        key
        for key in retrieved_keys
        if key in relevant_targets
    ]

    precision = len(relevant_found) / top_k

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
# CROSS-ENCODER SCORE AGGREGATION
# =========================================================

def aggregate_cross_encoder_scores(
    candidates,
    queries,
    reranker
):

    if not candidates:
        return []

    score_matrix = []

    for query_number, query in enumerate(queries, start=1):

        print(
            f"Scoring query {query_number}/{len(queries)}..."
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


def rank_by_scores(candidates, scores, top_k=5):

    ranked = []

    for candidate, score in zip(candidates, scores):

        result = candidate.copy()

        result["evaluation_score"] = float(score)

        ranked.append(result)

    ranked.sort(
        key=lambda item: item["evaluation_score"],
        reverse=True
    )

    return ranked[:top_k]


# =========================================================
# DISPLAY
# =========================================================

def print_metrics(name, metrics, coverage=None):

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

    if coverage is not None:

        print(
            f"Coverage    : {coverage:.4f}"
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


def print_comparison_table(all_metrics):

    print("\n" + "=" * 110)
    print("FINAL AVERAGE RETRIEVAL METRICS")
    print("=" * 110)

    print(
        f"{'Method':<40}"
        f"{'Precision@5':>15}"
        f"{'Recall@5':>15}"
        f"{'MRR':>15}"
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
            f"{method:<40}"
            f"{precision:>15.4f}"
            f"{recall:>15.4f}"
            f"{mrr:>15.4f}"
        )


# =========================================================
# MAIN EVALUATION
# =========================================================

def main():

    print("=" * 110)
    print("STAGE 9 - EXPANDED RETRIEVAL QUALITY EVALUATION")
    print("=" * 110)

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

    print("\nAll models and retrieval resources loaded.")

    # -----------------------------------------------------
    # METRIC STORAGE
    # -----------------------------------------------------

    methods = {

        "BM25": [],

        "Semantic Search": [],

        "RRF Hybrid": [],

        "Cross-Encoder - Original Query": [],

        "Cross-Encoder - Maximum Score": [],

        "Cross-Encoder - Average Score": [],

        "Cross-Encoder - Top-3 Average": []
    }

    coverage_results = []

    # -----------------------------------------------------
    # EVALUATE EACH QUESTION
    # -----------------------------------------------------

    for question_name, question_data in QUESTIONS.items():

        print("\n\n" + "=" * 110)
        print(question_name)
        print("=" * 110)

        original_query = question_data["original"]

        query_variations = question_data["variations"]

        targets = EVALUATION_TARGETS[question_name]

        print(
            "\nNumber of query variations:",
            len(query_variations)
        )

        # =================================================
        # 1. ORIGINAL QUERY BASELINES
        # =================================================

        print("\nRetrieving original-query candidates...")

        bm25_results = search_keyword_chunks(
            original_query,
            bm25,
            chunks,
            top_k=20
        )

        semantic_results = search_similar_chunks(
            original_query,
            embedding_model,
            index,
            metadata,
            top_k=20,
            context_window=0
        )

        # -------------------------------------------------
        # BM25
        # -------------------------------------------------

        bm25_metrics = calculate_metrics(
            bm25_results,
            targets
        )

        methods["BM25"].append(bm25_metrics)

        print_metrics(
            "BM25",
            bm25_metrics
        )

        # -------------------------------------------------
        # SEMANTIC SEARCH
        # -------------------------------------------------

        semantic_metrics = calculate_metrics(
            semantic_results,
            targets
        )

        methods["Semantic Search"].append(semantic_metrics)

        print_metrics(
            "Semantic Search",
            semantic_metrics
        )

        # -------------------------------------------------
        # RRF HYBRID
        # -------------------------------------------------

        rrf_results = reciprocal_rank_fusion(
            [bm25_results, semantic_results],
            rrf_k=60,
            top_k=5
        )

        rrf_metrics = calculate_metrics(
            rrf_results,
            targets
        )

        methods["RRF Hybrid"].append(rrf_metrics)

        print_metrics(
            "RRF Hybrid",
            rrf_metrics
        )

        # =================================================
        # 2. MULTI-QUERY CANDIDATE GENERATION
        # =================================================

        print("\nGenerating multi-query candidate pool...")

        all_candidates = []

        for query_number, query in enumerate(
            query_variations,
            start=1
        ):

            print(
                f"\nRetrieving query {query_number}/"
                f"{len(query_variations)}"
            )

            # BM25 candidates

            keyword_candidates = search_keyword_chunks(
                query,
                bm25,
                chunks,
                top_k=40
            )

            # Semantic candidates

            semantic_candidates = search_similar_chunks(
                query,
                embedding_model,
                index,
                metadata,
                top_k=40,
                context_window=0
            )

            all_candidates.extend(keyword_candidates)

            all_candidates.extend(semantic_candidates)

        # Remove duplicate chunks

        candidates = unique_results(all_candidates)

        print(
            "\nNumber of unique candidates:",
            len(candidates)
        )

        # -------------------------------------------------
        # CANDIDATE COVERAGE
        # -------------------------------------------------

        coverage = calculate_coverage(
            candidates,
            targets
        )

        coverage_results.append(coverage)

        print(
            f"Relevant target coverage: {coverage:.4f}"
        )

        # =================================================
        # 3. CROSS-ENCODER SCORE MATRIX
        # =================================================

        print(
            "\nScoring candidates against all query variations..."
        )

        score_matrix = aggregate_cross_encoder_scores(
            candidates,
            query_variations,
            reranker
        )

        if not score_matrix:

            print("No candidates available. Skipping question.")

            continue

        # =================================================
        # 4. ORIGINAL QUERY SCORE
        # =================================================

        original_scores = score_matrix[0]

        original_ranked = rank_by_scores(
            candidates,
            original_scores,
            top_k=5
        )

        original_metrics = calculate_metrics(
            original_ranked,
            targets
        )

        methods[
            "Cross-Encoder - Original Query"
        ].append(original_metrics)

        print_metrics(
            "Cross-Encoder - Original Query",
            original_metrics
        )

        # =================================================
        # 5. MAXIMUM SCORE AGGREGATION
        # =================================================

        maximum_scores = [

            max(scores)

            for scores in zip(*score_matrix)
        ]

        maximum_ranked = rank_by_scores(
            candidates,
            maximum_scores,
            top_k=5
        )

        maximum_metrics = calculate_metrics(
            maximum_ranked,
            targets
        )

        methods[
            "Cross-Encoder - Maximum Score"
        ].append(maximum_metrics)

        print_metrics(
            "Cross-Encoder - Maximum Score",
            maximum_metrics
        )

        # =================================================
        # 6. AVERAGE SCORE AGGREGATION
        # =================================================

        average_scores = [

            sum(scores) / len(scores)

            for scores in zip(*score_matrix)
        ]

        average_ranked = rank_by_scores(
            candidates,
            average_scores,
            top_k=5
        )

        average_metrics = calculate_metrics(
            average_ranked,
            targets
        )

        methods[
            "Cross-Encoder - Average Score"
        ].append(average_metrics)

        print_metrics(
            "Cross-Encoder - Average Score",
            average_metrics
        )

        # =================================================
        # 7. TOP-3 AVERAGE SCORE AGGREGATION
        # =================================================

        top3_scores = []

        for scores in zip(*score_matrix):

            best_three = sorted(
                scores,
                reverse=True
            )[:3]

            top3_scores.append(
                sum(best_three) / len(best_three)
            )

        top3_ranked = rank_by_scores(
            candidates,
            top3_scores,
            top_k=5
        )

        top3_metrics = calculate_metrics(
            top3_ranked,
            targets
        )

        methods[
            "Cross-Encoder - Top-3 Average"
        ].append(top3_metrics)

        print_metrics(
            "Cross-Encoder - Top-3 Average",
            top3_metrics
        )

        # =================================================
        # 8. DISPLAY TOP 5 RESULTS
        # =================================================

        print_top_results(
            "Top 5 - Maximum Score Aggregation",
            maximum_ranked
        )

        print_top_results(
            "Top 5 - Average Score Aggregation",
            average_ranked
        )

        print_top_results(
            "Top 5 - Top-3 Average Aggregation",
            top3_ranked
        )

    # =====================================================
    # FINAL AVERAGE COMPARISON
    # =====================================================

    print_comparison_table(methods)

    # -----------------------------------------------------
    # AVERAGE COVERAGE
    # -----------------------------------------------------

    average_coverage = (

        sum(coverage_results) / len(coverage_results)

        if coverage_results
        else 0.0
    )

    print(
        "\nAverage multi-query candidate coverage:",
        round(average_coverage, 4)
    )

    # -----------------------------------------------------
    # COMPLETION
    # -----------------------------------------------------

    print("\n" + "=" * 110)
    print("EXPANDED STAGE 9 EVALUATION COMPLETED")
    print("=" * 110)


if __name__ == "__main__":

    main()
