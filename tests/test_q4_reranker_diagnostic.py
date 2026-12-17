
import json
from pathlib import Path

from src.keyword_search import (
    build_bm25_index,
    search_keyword_chunks
)

from src.semantic_search import (
    load_search_resources,
    load_embedding_model,
    search_similar_chunks
)

from src.cross_encoder_reranker import (
    load_cross_encoder,
    rerank_results
)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

query = "How does generative AI differ from traditional AI?"

metadata_path = Path("data/processed/chunk_metadata.json")
index_path = Path("data/processed/faiss_index.bin")

print("=" * 75)
print("Q4 CROSS-ENCODER RETRIEVAL DIAGNOSTIC")
print("=" * 75)

with open(metadata_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

bm25 = build_bm25_index(chunks)

index, metadata = load_search_resources(
    index_path,
    metadata_path
)

model = load_embedding_model()
reranker = load_cross_encoder()


# --------------------------------------------------
# 2. RETRIEVE TOP 20 FROM BOTH SYSTEMS
# --------------------------------------------------

bm25_results = search_keyword_chunks(
    query,
    bm25,
    chunks,
    top_k=20
)

semantic_results = search_similar_chunks(
    query,
    model,
    index,
    metadata,
    top_k=20,
    context_window=1
)


# --------------------------------------------------
# 3. CREATE CANDIDATE POOL
# --------------------------------------------------

candidate_dictionary = {}

for result in bm25_results + semantic_results:

    chunk_id = result["chunk_id"]

    if chunk_id not in candidate_dictionary:
        candidate_dictionary[chunk_id] = result

candidates = list(candidate_dictionary.values())

bm25_ranks = {
    result["chunk_id"]: rank
    for rank, result in enumerate(bm25_results, start=1)
}

semantic_ranks = {
    result["chunk_id"]: rank
    for rank, result in enumerate(semantic_results, start=1)
}

print("\nCANDIDATE COUNTS")
print("-" * 75)

print("BM25 candidates:", len(bm25_results))
print("Semantic candidates:", len(semantic_results))
print("Unique candidates:", len(candidates))


# --------------------------------------------------
# 4. CROSS-ENCODER SCORE ALL CANDIDATES
# --------------------------------------------------

reranked = rerank_results(
    query=query,
    candidates=candidates,
    reranker=reranker,
    top_k=len(candidates)
)

cross_encoder_ranks = {
    result["chunk_id"]: result["rank"]
    for result in reranked
}


# --------------------------------------------------
# 5. FIND PAGE 6, CHUNK 6
# --------------------------------------------------

target = None

for result in reranked:

    if (
        int(result["page_number"]) == 6
        and int(result["chunk_number"]) == 6
    ):
        target = result
        break


print("\nTARGET PASSAGE: PAGE 6, CHUNK 6")
print("-" * 75)

if target is None:

    print("TARGET PASSAGE NOT FOUND IN CANDIDATE POOL.")

else:

    chunk_id = target["chunk_id"]

    print("Chunk ID:", chunk_id)

    print(
        "BM25 rank:",
        bm25_ranks.get(chunk_id, "Not retrieved")
    )

    print(
        "Semantic rank:",
        semantic_ranks.get(chunk_id, "Not retrieved")
    )

    print(
        "Cross-Encoder rank:",
        cross_encoder_ranks.get(chunk_id, "Not found")
    )

    print(
        "Cross-Encoder score:",
        f"{target['cross_encoder_score']:.6f}"
    )

    print("\nPASSAGE TEXT:")
    print(target["text"])


# --------------------------------------------------
# 6. DISPLAY TOP 10 CROSS-ENCODER RESULTS
# --------------------------------------------------

print("\nTOP 10 CROSS-ENCODER RESULTS")
print("-" * 75)

for result in reranked[:10]:

    print(
        f"Rank {result['rank']} | "
        f"Page {result['page_number']} | "
        f"Chunk {result['chunk_number']} | "
        f"Score {result['cross_encoder_score']:.6f}"
    )

    print(result["text"][:250].replace("\n", " "))
    print()


print("=" * 75)
print("Q4 DIAGNOSTIC COMPLETED")
print("=" * 75)
