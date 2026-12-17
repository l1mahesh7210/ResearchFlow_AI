
import json
from pathlib import Path

from src.cross_encoder_reranker import load_cross_encoder


def main():

    print("=" * 75)
    print("ACTUAL Q4 COMPARISON PASSAGE TEST")
    print("=" * 75)

    metadata_path = Path("data/processed/chunk_metadata.json")

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    query = (
        "What is the difference between generative AI "
        "and traditional AI?"
    )

    # Select the three consecutive chunks from page 6.
    target_chunks = [
        chunk for chunk in metadata
        if chunk["page_number"] == 6
        and chunk["chunk_number"] in [6, 7, 8]
    ]

    if not target_chunks:
        print("Target chunks not found!")
        return

    print("\nLoading Cross-Encoder model...")

    reranker = load_cross_encoder()

    pairs = [
        [query, chunk["text"]]
        for chunk in target_chunks
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(target_chunks, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    print("\nCROSS-ENCODER RESULTS")
    print("-" * 75)

    for rank, (chunk, score) in enumerate(ranked, start=1):

        print(f"\nRank: {rank}")
        print(f"Page: {chunk['page_number']}")
        print(f"Chunk: {chunk['chunk_number']}")
        print(f"Score: {float(score):.6f}")
        print("\nPassage:")
        print(chunk["text"])
        print("-" * 75)

    print("\nTEST COMPLETED")


if __name__ == "__main__":
    main()
