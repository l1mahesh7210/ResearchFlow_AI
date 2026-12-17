
import json
import re
from pathlib import Path


METADATA_PATH = Path("data/processed/chunk_metadata.json")


def main():

    print("=" * 75)
    print("Q4 PASSAGE INSPECTION")
    print("=" * 75)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # --------------------------------------------------
    # 1. Display every chunk from page 6
    # --------------------------------------------------

    print("\nPAGE 6: ALL CHUNKS")
    print("-" * 75)

    page_chunks = [
        chunk for chunk in metadata
        if chunk["page_number"] == 6
    ]

    for chunk in sorted(
        page_chunks,
        key=lambda item: item["chunk_number"]
    ):
        print(
            f"\nPage {chunk['page_number']} | "
            f"Chunk {chunk['chunk_number']} | "
            f"ID: {chunk['chunk_id']}"
        )

        print(chunk["text"])

    # --------------------------------------------------
    # 2. Search all chunks for comparison-related terms
    # --------------------------------------------------

    print("\n\nCOMPARISON-RELATED PASSAGES")
    print("-" * 75)

    patterns = [
        r"traditional AI",
        r"generative AI",
        r"discriminative",
        r"predictive model",
        r"analytical model",
        r"generative model",
        r"new content",
        r"existing data",
        r"classification",
        r"prediction",
    ]

    for chunk in metadata:

        text = chunk["text"]

        matches = [
            pattern
            for pattern in patterns
            if re.search(pattern, text, re.IGNORECASE)
        ]

        if matches:
            print(
                f"\nPage {chunk['page_number']} | "
                f"Chunk {chunk['chunk_number']}"
            )

            print("Matched terms:", ", ".join(matches))
            print("Text:", text)

    print("\n" + "=" * 75)
    print("PASSAGE INSPECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
