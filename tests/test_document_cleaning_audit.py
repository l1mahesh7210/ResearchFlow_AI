
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunk_metadata.json"
)


with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)


print("=" * 70)
print("DOCUMENT CLEANING AUDIT")
print("=" * 70)

print("\nTotal stored chunks:", len(metadata))


# Check unwanted content.
keywords = [
    "acknowledgements",
    "funding",
    "open access",
    "copyright",
    "all rights reserved"
]

print("\nUNWANTED CONTENT SCAN")
print("-" * 70)

for keyword in keywords:

    matches = [
        chunk
        for chunk in metadata
        if keyword in chunk["text"].casefold()
    ]

    print(f"\nKeyword: {keyword}")
    print("Matching chunks:", len(matches))

    for chunk in matches:

        print(
            "Page:",
            chunk["page_number"],
            "| Chunk:",
            chunk["chunk_number"]
        )

        print("Text:", chunk["text"][:300])


# Inspect page 1 and page 13.
print("\n\nPAGE 1 AND PAGE 13 INSPECTION")
print("-" * 70)

for page_number in [1, 13]:

    print(f"\nPAGE {page_number}")

    page_chunks = [
        chunk
        for chunk in metadata
        if chunk["page_number"] == page_number
    ]

    for chunk in page_chunks:

        print(
            f"\nChunk {chunk['chunk_number']}:"
        )

        print(chunk["text"][:500])


print("\n" + "=" * 70)
print("DOCUMENT CLEANING AUDIT COMPLETED")
print("=" * 70)
