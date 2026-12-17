
from src.semantic_search import expand_chunk_context


metadata = [
    # Original document, page 1
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 1,
        "chunk_id": "research_p1_c1",
        "text": "Artificial intelligence uses training data."
    },
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 2,
        "chunk_id": "research_p1_c2",
        "text": "Training data helps models learn patterns."
    },
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 3,
        "chunk_id": "research_p1_c3",
        "text": "Models learn patterns from examples."
    },

    # Same document, different page
    {
        "source": "research.pdf",
        "page_number": 2,
        "chunk_number": 1,
        "chunk_id": "research_p2_c1",
        "text": "This is content from page two."
    },

    # Different document, same page number
    {
        "source": "another.pdf",
        "page_number": 1,
        "chunk_number": 2,
        "chunk_id": "another_p1_c2",
        "text": "This belongs to another research paper."
    }
]


matched_chunk = metadata[1]


print("=" * 60)
print("CONTEXT BOUNDARY TEST")
print("=" * 60)


# Test 1: Same document and same page only.
result = expand_chunk_context(
    matched_chunk,
    metadata,
    window=1
)

retrieved_ids = [
    chunk["chunk_id"]
    for chunk in result["context_chunks"]
]

expected_ids = [
    "research_p1_c1",
    "research_p1_c2",
    "research_p1_c3"
]

print("\nTEST 1: DOCUMENT AND PAGE BOUNDARIES")

print("Retrieved IDs:", retrieved_ids)

if retrieved_ids == expected_ids:
    print("PASS: Only neighboring chunks from the same page retrieved.")
else:
    print("FAIL: Incorrect chunks retrieved.")


# Test 2: Window zero.
result_zero = expand_chunk_context(
    matched_chunk,
    metadata,
    window=0
)

zero_ids = [
    chunk["chunk_id"]
    for chunk in result_zero["context_chunks"]
]

print("\nTEST 2: ZERO CONTEXT WINDOW")

print("Retrieved IDs:", zero_ids)

if zero_ids == ["research_p1_c2"]:
    print("PASS: Only the matching chunk retrieved.")
else:
    print("FAIL: Unexpected neighboring chunks retrieved.")


# Test 3: Negative window validation.
print("\nTEST 3: NEGATIVE WINDOW VALIDATION")

try:
    expand_chunk_context(
        matched_chunk,
        metadata,
        window=-1
    )

    print("FAIL: Negative window was accepted.")

except ValueError:
    print("PASS: Negative window correctly rejected.")


print("\n" + "=" * 60)
print("BOUNDARY TESTS COMPLETED")
print("=" * 60)
