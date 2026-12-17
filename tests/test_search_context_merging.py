
from src.semantic_search import merge_search_contexts


def create_chunk(number, text):
    return {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": number,
        "chunk_id": f"research_p1_c{number}",
        "text": text
    }


# First search result: chunks 4, 5 and 6.
result_1 = {
    "context_chunks": [
        create_chunk(
            4,
            "Artificial intelligence systems process large datasets."
        ),
        create_chunk(
            5,
            "large datasets. These systems learn complex patterns."
        ),
        create_chunk(
            6,
            "learn complex patterns. They generate useful predictions."
        )
    ]
}


# Second search result: chunks 5, 6 and 7.
result_2 = {
    "context_chunks": [
        create_chunk(
            5,
            "large datasets. These systems learn complex patterns."
        ),
        create_chunk(
            6,
            "learn complex patterns. They generate useful predictions."
        ),
        create_chunk(
            7,
            "They generate useful predictions. This supports decisions."
        )
    ]
}


# Third search result: chunks 9, 10 and 11.
result_3 = {
    "context_chunks": [
        create_chunk(
            9,
            "Another section introduces research methodology."
        ),
        create_chunk(
            10,
            "research methodology. The researchers collect evidence."
        ),
        create_chunk(
            11,
            "The researchers collect evidence. Results are evaluated."
        )
    ]
}


print("=" * 60)
print("SEARCH CONTEXT MERGING TEST")
print("=" * 60)


search_results = [
    result_1,
    result_2,
    result_3
]


merged_result = merge_search_contexts(search_results)


print("\nUNIQUE CONTEXT CHUNKS:")

for chunk in merged_result["context_chunks"]:
    print(
        f"Chunk {chunk['chunk_number']}: "
        f"{chunk['text']}"
    )


print("\nEXPANDED CONTEXT:")
print(merged_result["expanded_text"])


print("\nVALIDATION:")

expected_numbers = [4, 5, 6, 7, 9, 10, 11]

actual_numbers = [
    int(chunk["chunk_number"])
    for chunk in merged_result["context_chunks"]
]

if actual_numbers == expected_numbers:
    print("PASS: Duplicate chunks removed.")
else:
    print("FAIL: Duplicate removal or ordering incorrect.")


if len(merged_result["context_chunks"]) == 7:
    print("PASS: Seven unique chunks retained.")
else:
    print("FAIL: Incorrect number of unique chunks.")


if merged_result["expanded_text"].count(
    "large datasets."
) == 1:
    print("PASS: Overlapping text merged without duplication.")
else:
    print("FAIL: Overlapping text still contains duplication.")


if "\n\n" in merged_result["expanded_text"]:
    print("PASS: Gap between nonconsecutive chunks preserved.")
else:
    print("FAIL: Missing separation between sections.")


print("\n" + "=" * 60)
print("SEARCH CONTEXT MERGING TEST COMPLETED")
print("=" * 60)
