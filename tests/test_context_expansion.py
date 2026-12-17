
from src.semantic_search import expand_chunk_context


metadata = [
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 1,
        "chunk_id": "research_page_1_chunk_1",
        "text": (
            "Artificial intelligence can generate "
            "new content using training data."
        )
    },
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 2,
        "chunk_id": "research_page_1_chunk_2",
        "text": (
            "using training data. These systems can "
            "create text and images."
        )
    },
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 3,
        "chunk_id": "research_page_1_chunk_3",
        "text": (
            "create text and images. They can also "
            "support human decision making."
        )
    }
]


# Select the second chunk as the matching result.
matched_chunk = metadata[1]


print("=" * 60)
print("CONTEXT EXPANSION TEST")
print("=" * 60)


result = expand_chunk_context(
    matched_chunk,
    metadata,
    window=1
)


print("\nMATCHED CHUNK:")
print(matched_chunk["text"])


print("\nRETRIEVED CONTEXT CHUNKS:")

for chunk in result["context_chunks"]:
    print(
        f"Chunk {chunk['chunk_number']}: "
        f"{chunk['text']}"
    )


print("\nEXPANDED TEXT:")
print(result["expanded_text"])


print("\nVALIDATION:")

expected_text = (
    "Artificial intelligence can generate new content "
    "using training data. These systems can create text "
    "and images. They can also support human decision making."
)

if len(result["context_chunks"]) == 3:
    print("PASS: All three context chunks retrieved.")
else:
    print("FAIL: Incorrect number of context chunks.")

if result["expanded_text"] == expected_text:
    print("PASS: Overlapping content removed correctly.")
else:
    print("FAIL: Expanded text does not match expected output.")
