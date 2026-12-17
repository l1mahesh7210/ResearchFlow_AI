
import json
from pathlib import Path


CHUNKS_PATH = Path("data/processed/chunks.json")


# Relevance labels:
# 2 = Highly relevant
# 1 = Relevant supporting information
# 0 = Not relevant

EVALUATION_TARGETS = {
    "Q1 - Definition of generative AI": {
        (1, 2): 2,
        (2, 4): 2,
        (13, 3): 2,
    },

    "Q2 - Opportunities and risks": {
        (7, 11): 1,
        (7, 12): 2,
        (7, 13): 1,
        (8, 2): 2,
        (8, 3): 2,
        (8, 4): 2,
        (8, 5): 2,
        (8, 6): 1,
        (8, 9): 2,
        (10, 6): 2,
        (10, 8): 2,
        (10, 14): 2,
        (11, 6): 2,
        (11, 8): 1,
        (11, 9): 1,
        (11, 15): 2,
    },

    "Q3 - Limitations of generative AI": {
        (7, 5): 2,
        (7, 6): 2,
        (9, 6): 1,
        (7, 11): 1,
        (7, 12): 2,
        (8, 2): 2,
        (8, 5): 2,
        (9, 4): 1,
        (9, 5): 2,
    },

    "Q4 - Generative AI vs traditional AI": {
        (6, 8): 2,
    },
}


def main():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    chunks = data["chunks"]

    chunk_lookup = {
        (chunk["page_number"], chunk["chunk_number"]): chunk
        for chunk in chunks
    }

    print("=" * 80)
    print("STAGE 9 - RELEVANCE LABEL VERIFICATION")
    print("=" * 80)

    missing_count = 0

    for question, targets in EVALUATION_TARGETS.items():

        print("\n" + "=" * 80)
        print(question)
        print("=" * 80)

        for (page, chunk_number), relevance in targets.items():

            key = (page, chunk_number)
            chunk = chunk_lookup.get(key)

            if chunk is None:
                print(
                    f"\nMISSING: Page {page}, "
                    f"Chunk {chunk_number}"
                )
                missing_count += 1
                continue

            label_name = {
                2: "HIGHLY RELEVANT",
                1: "RELEVANT",
                0: "NOT RELEVANT",
            }[relevance]

            print(
                f"\nPage {page} | Chunk {chunk_number} "
                f"| Label: {relevance} ({label_name})"
            )

            print(chunk["text"])

    print("\n" + "=" * 80)
    print("RELEVANCE LABEL VERIFICATION SUMMARY")
    print("=" * 80)

    total_targets = sum(
        len(targets)
        for targets in EVALUATION_TARGETS.values()
    )

    print("Total question-target labels:", total_targets)
    print("Missing passages:", missing_count)

    if missing_count == 0:
        print("All target passages were found.")
    else:
        print("Please investigate the missing passages.")

    print("=" * 80)


if __name__ == "__main__":
    main()
