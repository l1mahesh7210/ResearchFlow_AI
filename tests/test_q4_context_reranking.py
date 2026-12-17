
import json
from pathlib import Path

from src.cross_encoder_reranker import load_cross_encoder


def main():

    print("=" * 75)
    print("Q4 CONTEXT-AWARE RERANKING TEST")
    print("=" * 75)

    metadata_path = Path("data/processed/chunk_metadata.json")

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    query = "What is the difference between generative AI and traditional AI?"

    page_chunks = sorted(
        [
            chunk for chunk in metadata
            if chunk["page_number"] == 6
            and chunk["chunk_number"] in [6, 7, 8, 9]
        ],
        key=lambda item: item["chunk_number"]
    )

    # Individual chunks
    individual_candidates = [
        {
            "name": f"Page 6 Chunk {chunk['chunk_number']}",
            "text": chunk["text"]
        }
        for chunk in page_chunks
    ]

    # Combined chunks 7 and 8
    chunk_7 = next(
        chunk for chunk in page_chunks
        if chunk["chunk_number"] == 7
    )

    chunk_8 = next(
        chunk for chunk in page_chunks
        if chunk["chunk_number"] == 8
    )

    combined_candidate = {
        "name": "Page 6 Chunks 7 + 8 Combined",
        "text": chunk_7["text"] + " " + chunk_8["text"]
    }

    candidates = individual_candidates + [combined_candidate]

    print("\nLoading Cross-Encoder...")
    reranker = load_cross_encoder()

    pairs = [
        [query, candidate["text"]]
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    results = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    print("\nRESULTS")
    print("-" * 75)

    for rank, (candidate, score) in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Candidate: {candidate['name']}")
        print(f"Score: {float(score):.6f}")
        print("Text preview:")
        print(candidate["text"][:700])

    print("\n" + "=" * 75)
    print("CONTEXT-AWARE RERANKING TEST COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
