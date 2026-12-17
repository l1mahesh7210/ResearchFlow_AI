
import sys
from pathlib import Path

# Add project root to python import path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.retrieval_pipeline import (
    load_retrieval_resources,
    retrieve_relevant_chunks
)


# =========================================================
# TEST QUESTIONS
# =========================================================

TEST_QUESTIONS = {
    "RELEVANT": [
        "What is generative AI?",
        "How do generative AI models create new content?",
        "What are the applications of generative AI?"
    ],

    "UNRELATED": [
        "What is the population of Tokyo?",
        "Who won the FIFA World Cup in 2022?",
        "What is the chemical formula of water?"
    ]
}


# =========================================================
# DISPLAY RETRIEVAL SCORES
# =========================================================

def evaluate_questions(resources):

    results = {}

    for category, questions in TEST_QUESTIONS.items():

        print("\n" + "=" * 75)
        print(f"{category} QUESTIONS")
        print("=" * 75)

        category_scores = []

        for question in questions:

            print("\nQuestion:", question)

            retrieved = retrieve_relevant_chunks(
                query=question,
                top_k=5,
                candidate_k=40,
                max_scoring_queries=1,
                resources=resources
            )

            scores = []

            if not retrieved:
                print("No chunks retrieved.")
                continue

            for result in retrieved:

                score = result["cross_encoder_score"]
                scores.append(score)

                print("\nRank:", result["rank"])
                print("Cross-Encoder score:", round(score, 4))
                print("Page:", result.get("page_number", "N/A"))
                print("Chunk ID:", result.get("chunk_id", "N/A"))
                print("Text:", result["text"][:250].replace("\n", " "))

            category_scores.append(scores)

            print("\nTop score:", round(max(scores), 4))
            print("Lowest top-5 score:", round(min(scores), 4))

        results[category] = category_scores

    return results


# =========================================================
# SUMMARY
# =========================================================

def display_summary(results):

    print("\n" + "=" * 75)
    print("RELEVANCE SCORE EVALUATION SUMMARY")
    print("=" * 75)

    for category, question_scores in results.items():

        all_scores = [
            score
            for scores in question_scores
            for score in scores
        ]

        if not all_scores:
            print(f"\n{category}: No scores available")
            continue

        print(f"\n{category} QUESTIONS")
        print("Number of scores:", len(all_scores))
        print("Minimum score:", round(min(all_scores), 4))
        print("Maximum score:", round(max(all_scores), 4))
        print(
            "Average score:",
            round(sum(all_scores) / len(all_scores), 4)
        )


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("STAGE 11 - CROSS-ENCODER RELEVANCE SCORE EVALUATION")
    print("=" * 75)

    resources = load_retrieval_resources()

    results = evaluate_questions(resources)

    display_summary(results)

    print("\n" + "=" * 75)
    print("RELEVANCE SCORE EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
