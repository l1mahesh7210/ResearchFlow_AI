
import json
from pathlib import Path


TARGETS = {
    "Q1 - Definition of generative AI": [
        (1, 2),
        (2, 4),
        (13, 3)
    ],

    "Q2 - Opportunities and risks": [
        (8, 2),
        (10, 13),
        (11, 6),
        (11, 8),
        (11, 15),
        (1, 5)
    ],

    "Q3 - Limitations of generative AI": [
        (7, 5),
        (7, 6),
        (9, 8),
        (10, 11)
    ],

    "Q4 - Generative AI vs traditional AI": [
        (6, 8),
        (6, 7)
    ]
}


def load_chunks():

    path = Path("data/processed/chunks.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["chunks"]


def main():

    print("=" * 75)
    print("STAGE 9 - RELEVANCE TARGET INSPECTION")
    print("=" * 75)

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    chunk_map = {
        (chunk["page_number"], chunk["chunk_number"]): chunk
        for chunk in chunks
    }

    for question, targets in TARGETS.items():

        print("\n" + "=" * 75)
        print(question)
        print("=" * 75)

        for page_number, chunk_number in targets:

            print(
                f"\nPage {page_number} | "
                f"Chunk {chunk_number}"
            )

            chunk = chunk_map.get(
                (page_number, chunk_number)
            )

            if chunk is None:

                print("ERROR: Target chunk not found.")
                continue

            print(chunk["text"])

    print("\n" + "=" * 75)
    print("TARGET INSPECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
