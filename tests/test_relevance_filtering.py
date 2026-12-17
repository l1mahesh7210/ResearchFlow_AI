
from src.semantic_search import filter_search_results


results = [
    {
        "rank": 1,
        "similarity_score": 0.87,
        "chunk_id": "chunk_1",
        "text": "Artificial intelligence and machine learning."
    },
    {
        "rank": 2,
        "similarity_score": 0.79,
        "chunk_id": "chunk_2",
        "text": "Neural networks learn patterns from data."
    },
    {
        "rank": 3,
        "similarity_score": 0.42,
        "chunk_id": "chunk_3",
        "text": "Research methodology and data collection."
    },
    {
        "rank": 4,
        "similarity_score": 0.21,
        "chunk_id": "chunk_4",
        "text": "Financial accounting and business management."
    }
]


print("=" * 60)
print("RELEVANCE FILTERING TEST")
print("=" * 60)


# Test 1: Default threshold.
filtered = filter_search_results(results)

print("\nTEST 1: DEFAULT THRESHOLD (0.50)")

for result in filtered:
    print(
        result["chunk_id"],
        "Score:",
        result["similarity_score"]
    )

if len(filtered) == 2:
    print("PASS: Two relevant results retained.")
else:
    print("FAIL: Incorrect number of results.")


# Test 2: Higher threshold.
strict_filtered = filter_search_results(
    results,
    threshold=0.80
)

print("\nTEST 2: STRICT THRESHOLD (0.80)")

if len(strict_filtered) == 1:
    print("PASS: Only the highest-scoring result retained.")
else:
    print("FAIL: Strict filtering incorrect.")


# Test 3: Zero threshold.
zero_filtered = filter_search_results(
    results,
    threshold=0.0
)

print("\nTEST 3: ZERO THRESHOLD")

if len(zero_filtered) == 4:
    print("PASS: All four positive-score results retained.")
else:
    print("FAIL: Zero threshold filtering incorrect.")


# Test 4: Invalid threshold.
print("\nTEST 4: INVALID THRESHOLD")

try:
    filter_search_results(
        results,
        threshold=1.5
    )

    print("FAIL: Invalid threshold accepted.")

except ValueError:
    print("PASS: Invalid threshold rejected.")


# Test 5: Empty results.
print("\nTEST 5: EMPTY SEARCH RESULTS")

empty_filtered = filter_search_results([])

if empty_filtered == []:
    print("PASS: Empty results handled correctly.")
else:
    print("FAIL: Empty results handling incorrect.")


print("\n" + "=" * 60)
print("RELEVANCE FILTERING TEST COMPLETED")
print("=" * 60)
