
import json
from pathlib import Path


PAGES_TO_INSPECT = [7, 8, 9, 10, 11]


def main():

    path = Path("data/processed/chunks.json")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = data["chunks"]

    print("=" * 75)
    print("STAGE 9 - ADDITIONAL PASSAGE INSPECTION")
    print("=" * 75)

    for page in PAGES_TO_INSPECT:

        print("\n" + "=" * 75)
        print(f"PAGE {page}")
        print("=" * 75)

        page_chunks = [
            chunk for chunk in chunks
            if chunk["page_number"] == page
        ]

        for chunk in page_chunks:

            print(
                f"\nPage {page} | "
                f"Chunk {chunk['chunk_number']}"
            )

            print(chunk["text"])

    print("\n" + "=" * 75)
    print("ADDITIONAL PASSAGE INSPECTION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
