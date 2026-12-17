
from src.semantic_search import merge_overlapping_chunks


chunks = [
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 1,
        "text": "Artificial intelligence can generate new content using training data."
    },
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 2,
        "text": "using training data. These systems can create text and images."
    },
    {
        "source": "research.pdf",
        "page_number": 1,
        "chunk_number": 3,
        "text": "create text and images. They can also support human decision making."
    }
]


print("=" * 60)
print("CHUNK OVERLAP REMOVAL TEST")
print("=" * 60)

merged_text = merge_overlapping_chunks(chunks)

print("\nMERGED TEXT:")
print(merged_text)

expected_text = (
    "Artificial intelligence can generate new content "
    "using training data. These systems can create text "
    "and images. They can also support human decision making."
)

print("\nVALIDATION:")

if merged_text == expected_text:
    print("PASS: Duplicate words removed correctly.")
else:
    print("FAIL: Merged text does not match expected output.")
    print("Expected:", expected_text)
