
from src.retrieval_pipeline import (
    load_retrieval_resources,
    retrieve_relevant_chunks
)

from tests.test_stage9_fair_aggregation import QUESTIONS

from tests.test_stage9_relevance_labels import EVALUATION_TARGETS


# =========================================================
# EVALUATION METRICS
# =========================================================

def calculate_metrics(results, relevance_targets, top_k=5):

    relevant_found = 0
    reciprocal_rank = 0.0

    for rank, result in enumerate(results[:top_k], start=1):

        chunk_position = (
            result["page_number"],
            result["chunk_number"]
        )

        if relevance_targets.get(chunk_position, 0) > 0:

            relevant_found += 1

            if reciprocal_rank == 0:
                reciprocal_rank = 1.0 / rank

    total_relevant = sum(
        1 for label in relevance_targets.values()
        if label > 0
    )

    precision = relevant_found / top_k

    recall = (
        relevant_found / total_relevant
        if total_relevant > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank
    }


# =========================================================
# MAIN EVALUATION
# =========================================================

def main():

    print("=" * 80)
    print("STAGE 9 - FINAL RETRIEVAL PIPELINE EVALUATION")
    print("=" * 80)

    # Load models and indexes only once
    resources = load_retrieval_resources()

    all_metrics = []

    for question_name, question_data in QUESTIONS.items():

        print("\n" + "=" * 80)
        print(question_name)
        print("=" * 80)

        variations = question_data["variations"]

        original_query = variations[0]

        print(f"\nOriginal query: {original_query}")
        print(f"Query variations: {len(variations)}")

        # Retrieve final results
        results = retrieve_relevant_chunks(
            query=original_query,
            query_variations=variations,
            top_k=5,
            candidate_k=40,
            max_scoring_queries=4,
            resources=resources
        )

        # Display retrieved chunks
        print("\nFINAL TOP 5 RESULTS")
        print("-" * 80)

        for result in results:

            print(
                f"\nRank: {result['rank']} | "
                f"Page: {result['page_number']} | "
                f"Chunk: {result['chunk_number']}"
            )

            print(
                "Cross-Encoder Score:",
                round(result["cross_encoder_score"], 4)
            )

            print("Text:")
            print(result["text"][:350])
            print("-" * 80)

        # Calculate evaluation metrics
        relevance_targets = EVALUATION_TARGETS[question_name]

        metrics = calculate_metrics(
            results,
            relevance_targets,
            top_k=5
        )

        all_metrics.append(metrics)

        print("\nQUESTION METRICS")
        print(f"Precision@5: {metrics['precision']:.4f}")
        print(f"Recall@5:    {metrics['recall']:.4f}")
        print(f"MRR:         {metrics['mrr']:.4f}")

    # =====================================================
    # FINAL AVERAGE
    # =====================================================

    print("\n" + "=" * 80)
    print("FINAL RETRIEVAL PIPELINE RESULTS")
    print("=" * 80)

    average_precision = sum(
        item["precision"] for item in all_metrics
    ) / len(all_metrics)

    average_recall = sum(
        item["recall"] for item in all_metrics
    ) / len(all_metrics)

    average_mrr = sum(
        item["mrr"] for item in all_metrics
    ) / len(all_metrics)

    print(f"\nAverage Precision@5: {average_precision:.4f}")
    print(f"Average Recall@5:    {average_recall:.4f}")
    print(f"Average MRR:         {average_mrr:.4f}")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
