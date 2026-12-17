
import json
from pathlib import Path

from src.cross_encoder_reranker import load_cross_encoder


QUERY = (
    "What is the difference between generative AI "
    "and traditional AI?"
)


def find_overlap(first_text, second_text, max_words=60):
    first_words = first_text.split()
    second_words = second_text.split()

    maximum = min(
        len(first_words),
        len(second_words),
        max_words
    )

    for size in range(maximum, 0, -1):
        first_part = first_words[-size:]
        second_part = second_words[:size]

        if first_part == second_part:
            return size

    return 0


def main():
    print("=" * 75)
    print("Q4 OVERLAP CLEANUP TEST")
    print("=" * 75)

    metadata_path = Path("data/processed/chunk_metadata.json")

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    chunk7 = next(
        chunk for chunk in metadata
        if chunk["page_number"] == 6
        and chunk["chunk_number"] == 7
    )

    chunk8 = next(
        chunk for chunk in metadata
        if chunk["page_number"] == 6
        and chunk["chunk_number"] == 8
    )

    text7 = chunk7["text"]
    text8 = chunk8["text"]

    overlap_count = find_overlap(text7, text8)

    cleaned_combined = " ".join(
        text7.split() + text8.split()[overlap_count:]
    )

    raw_combined = text7 + " " + text8

    print("\nOVERLAP ANALYSIS")
    print("-" * 75)
    print("Chunk 7 words:", len(text7.split()))
    print("Chunk 8 words:", len(text8.split()))
    print("Overlapping words:", overlap_count)
    print("Raw combined words:", len(raw_combined.split()))
    print("Cleaned combined words:", len(cleaned_combined.split()))

    print("\nCLEANED COMBINED TEXT")
    print("-" * 75)
    print(cleaned_combined)

    print("\nLoading Cross-Encoder...")
    reranker = load_cross_encoder()

    candidates = [
        {
            "name": "Chunk 8 only",
            "text": text8
        },
        {
            "name": "Raw chunks 7 + 8",
            "text": raw_combined
        },
        {
            "name": "Cleaned chunks 7 + 8",
            "text": cleaned_combined
        }
    ]

    pairs = [
        [QUERY, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    results = []

    for candidate, score in zip(candidates, scores):
        results.append({
            "name": candidate["name"],
            "score": float(score),
            "word_count": len(candidate["text"].split())
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    print("\nRERANKING RESULTS")
    print("-" * 75)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Candidate:", result["name"])
        print("Score:", round(result["score"], 6))
        print("Words:", result["word_count"])

    print("\n" + "=" * 75)
    print("OVERLAP CLEANUP TEST COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
