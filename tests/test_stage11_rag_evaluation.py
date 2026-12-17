
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_answer import (
    generate_rag_answer,
    INSUFFICIENT_INFORMATION
)


# =========================================================
# STAGE 11 - RAG ANSWER QUALITY EVALUATION
# =========================================================

TEST_QUESTIONS = [
    (
        "Q1 - Definition",
        "What is generative AI?",
        True
    ),
    (
        "Q2 - Working",
        "How do generative AI models create new content?",
        True
    ),
    (
        "Q3 - Applications",
        "What are the applications of generative AI?",
        True
    ),
    (
        "Q4 - Comparison",
        "What is the difference between traditional AI and generative AI?",
        True
    ),
    (
        "Q5 - Unsupported question",
        "What is the population of Tokyo?",
        False
    )
]


def main():

    print("=" * 80)
    print("STAGE 11 - RAG ANSWER QUALITY EVALUATION")
    print("=" * 80)

    results = []

    for test_name, question, should_generate in TEST_QUESTIONS:

        print("\n" + "=" * 80)
        print(test_name)
        print("=" * 80)

        print("\nQuestion:", question)

        result = generate_rag_answer(
            question=question,
            top_k=5,
            max_words=3000,
            num_predict=500
        )

        answer = result.get("answer", "").strip()

        assert answer, "Pipeline returned an empty answer."

        generation_completed = result.get(
            "generation_completed",
            result.get("statistics", {}).get(
                "generation_completed",
                False
            )
        )

        if should_generate:

            # Supported questions must generate an LLM answer.
            assert generation_completed, (
                "Expected LLM generation for a supported question."
            )

            assert result.get("sources"), (
                "Supported answer must contain valid sources."
            )

            assert result.get("citations"), (
                "Supported answer must contain citations."
            )

            assert not result.get("llm_generation_skipped", False), (
                "LLM generation should not be skipped."
            )

            test_status = "PASSED - Answer generated with citations"

        else:

            # Unsupported questions must be rejected before generation.
            assert not generation_completed, (
                "Unsupported question should not generate an LLM answer."
            )

            assert result.get("llm_generation_skipped") is True, (
                "LLM generation should be skipped for unsupported questions."
            )

            assert answer == INSUFFICIENT_INFORMATION, (
                "Unsupported question did not return the expected rejection."
            )

            assert not result.get("sources"), (
                "Unsupported question should not return source citations."
            )

            assert not result.get("citations"), (
                "Unsupported question should not return citations."
            )

            test_status = "PASSED - Unsupported question correctly rejected"

        print("\nANSWER:")
        print("-" * 60)
        print(answer)

        print("\nSOURCE CITATIONS:")
        print(result.get("formatted_citations", []))

        print("\nGENERATION COMPLETED:", generation_completed)
        print("TEST RESULT:", test_status)

        results.append({
            "name": test_name,
            "question": question,
            "status": "PASSED",
            "generation_completed": generation_completed,
            "sources": len(result.get("sources", []))
        })

    # =====================================================
    # FINAL EVALUATION SUMMARY
    # =====================================================

    print("\n" + "=" * 80)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 80)

    total = len(results)
    passed = sum(
        1 for item in results
        if item["status"] == "PASSED"
    )
    failed = total - passed

    print("Total questions:", total)
    print("Successful tests:", passed)
    print("Failed tests:", failed)

    print("\nDETAILED RESULTS:")
    print("-" * 80)

    for item in results:
        print(
            f"{item['name']}: {item['status']} | "
            f"Generation: {item['generation_completed']} | "
            f"Sources: {item['sources']}"
        )

    assert failed == 0, "Some RAG evaluation tests failed."

    print("\nALL STAGE 11 RAG EVALUATION TESTS PASSED!")


if __name__ == "__main__":
    main()
