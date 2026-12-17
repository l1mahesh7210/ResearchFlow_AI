
import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline import generate_rag_response


# =========================================================
# STAGE 10 - FINAL RAG PIPELINE TEST
# =========================================================

TEST_QUESTIONS = [
    (
        "Q1 - Definition of generative AI",
        "What is generative AI?"
    ),
    (
        "Q2 - How generative AI works",
        "How do generative AI models create new content?"
    ),
    (
        "Q3 - Applications of generative AI",
        "What are the applications of generative AI?"
    ),
    (
        "Q4 - Traditional AI vs generative AI",
        "What is the difference between traditional AI and generative AI?"
    ),
    (
        "Q5 - Unrelated question",
        "What is the population of Tokyo?"
    )
]


def validate_result(question, result):

    required_keys = [
        "query",
        "retrieved_chunks",
        "context",
        "prompt",
        "grounding_instructions",
        "sources",
        "citations",
        "formatted_citations",
        "statistics"
    ]

    assert isinstance(result, dict)

    for key in required_keys:
        assert key in result, f"Missing result field: {key}"

    assert result["query"] == question

    assert isinstance(result["retrieved_chunks"], list)
    assert isinstance(result["sources"], list)
    assert isinstance(result["citations"], list)

    assert isinstance(result["context"], str)
    assert isinstance(result["prompt"], str)
    assert isinstance(result["grounding_instructions"], str)
    assert isinstance(result["formatted_citations"], str)

    assert len(result["sources"]) == len(result["retrieved_chunks"])
    assert len(result["citations"]) == len(result["retrieved_chunks"])

    statistics = result["statistics"]

    assert statistics["context_words"] <= statistics["max_context_words"]

    assert statistics["retrieved_chunks"] >= statistics["unique_chunks"]

    assert statistics["duplicates_removed"] == (
        statistics["retrieved_chunks"] - statistics["unique_chunks"]
    )

    assert question in result["prompt"]


def main():

    print("=" * 80)
    print("STAGE 10 - FINAL RAG PIPELINE EVALUATION")
    print("=" * 80)

    successful_tests = 0

    for test_name, question in TEST_QUESTIONS:

        print("\n" + "=" * 80)
        print(test_name)
        print("=" * 80)

        print("Question:", question)

        result = generate_rag_response(
            query=question,
            top_k=5,
            max_words=3000
        )

        validate_result(question, result)

        stats = result["statistics"]

        print("\nRAG PIPELINE STATISTICS")
        print("-" * 50)

        print("Retrieved chunks:", stats["retrieved_chunks"])
        print("Unique chunks:", stats["unique_chunks"])
        print("Duplicates removed:", stats["duplicates_removed"])
        print("Context words:", stats["context_words"])
        print("Prompt words:", stats["prompt_words"])
        print("Sources:", len(result["sources"]))
        print("Citations:", len(result["citations"]))

        print("\nFormatted citations:")
        print(result["formatted_citations"])

        print("\nTest passed!")

        successful_tests += 1

    print("\n" + "=" * 80)
    print("FINAL STAGE 10 TEST SUMMARY")
    print("=" * 80)

    print("Total tests:", len(TEST_QUESTIONS))
    print("Successful tests:", successful_tests)
    print("Failed tests:", len(TEST_QUESTIONS) - successful_tests)

    assert successful_tests == len(TEST_QUESTIONS)

    print("\nAll final RAG pipeline tests passed!")


if __name__ == "__main__":
    main()
