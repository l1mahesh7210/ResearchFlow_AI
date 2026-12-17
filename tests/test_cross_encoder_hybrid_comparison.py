
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.keyword_search import build_bm25_index, search_keyword_chunks
from src.semantic_search import (
    load_search_resources,
    search_similar_chunks
)
from src.hybrid_search import hybrid_search
from src.cross_encoder_reranker import (
    load_cross_encoder,
    rerank_results
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHUNKS_PATH = Path("data/processed/chunks.json")
INDEX_PATH = Path("data/processed/faiss_index.bin")
METADATA_PATH = Path("data/processed/chunk_metadata.json")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CANDIDATE_K = 20
TOP_K = 5

QUESTIONS = [
    "What are the limitations of generative AI?",
    "What is generative AI?",
    "What are the opportunities and risks of generative AI?",
    "What is the difference between generative AI and traditional AI?"
]


# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------

def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)
    
    chunks = data["chunks"]
    print("Total chunks loaded:", len(chunks))

    return chunks


def main():

    print("=" * 75)
    print("CROSS-ENCODER VS RRF HYBRID EVALUATION")
    print("=" * 75)

    # Load chunks.
    chunks = load_chunks()

    print("\nTotal chunks loaded:", len(chunks))

    # Build BM25.
    bm25 = build_bm25_index(chunks)

    print("BM25 index created successfully!")

    # Load FAISS and metadata.
    index, metadata = load_search_resources(
        INDEX_PATH,
        METADATA_PATH
    )

    # Load embedding model.
    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    print("Embedding model loaded!")

    # Load Cross-Encoder.
    print("\nLoading Cross-Encoder...")

    reranker = load_cross_encoder()

    print("Cross-Encoder loaded!")

    # --------------------------------------------------
    # EVALUATE EACH QUESTION
    # --------------------------------------------------

    for question_number, query in enumerate(QUESTIONS, start=1):

        print("\n" + "=" * 75)
        print(f"QUESTION {question_number}: {query}")
        print("=" * 75)

        # ==============================================
        # METHOD 1: RRF HYBRID SEARCH
        # ==============================================

        rrf_output = hybrid_search(
            query=query,
            bm25=bm25,
            chunks=chunks,
            model=embedding_model,
            index=index,
            metadata=metadata,
            candidate_k=CANDIDATE_K,
            top_k=TOP_K,
            context_window=0
        )

        rrf_results = rrf_output["results"]

        # ==============================================
        # METHOD 2: CROSS-ENCODER HYBRID SEARCH
        # ==============================================

        bm25_results = search_keyword_chunks(
            query=query,
            bm25=bm25,
            chunks=chunks,
            top_k=CANDIDATE_K
        )

        semantic_results = search_similar_chunks(
            query=query,
            model=embedding_model,
            index=index,
            metadata=metadata,
            top_k=CANDIDATE_K,
            context_window=0
        )

        # Combine candidates and remove duplicate chunk IDs.
        candidate_map = {}

        for result in bm25_results + semantic_results:

            chunk_id = result["chunk_id"]

            if chunk_id not in candidate_map:
                candidate_map[chunk_id] = result

        candidates = list(candidate_map.values())

        cross_encoder_results = rerank_results(
            query=query,
            candidates=candidates,
            reranker=reranker,
            top_k=TOP_K
        )

        # ==============================================
        # DISPLAY RRF RESULTS
        # ==============================================

        print("\nRRF HYBRID RESULTS")
        print("-" * 75)

        for result in rrf_results:

            print(
                f"Rank {result['rank']} | "
                f"Page {result['page_number']} | "
                f"Chunk {result['chunk_number']} | "
                f"RRF Score: {result['rrf_score']:.6f}"
            )

            print(result["text"][:250])
            print()

        # ==============================================
        # DISPLAY CROSS-ENCODER RESULTS
        # ==============================================

        print("\nCROSS-ENCODER RESULTS")
        print("-" * 75)

        for result in cross_encoder_results:

            print(
                f"Rank {result['rank']} | "
                f"Page {result['page_number']} | "
                f"Chunk {result['chunk_number']} | "
                f"CE Score: {result['cross_encoder_score']:.6f}"
            )

            print(result["text"][:250])
            print()

        # ==============================================
        # COMPARE OVERLAP
        # ==============================================

        rrf_ids = {
            result["chunk_id"]
            for result in rrf_results
        }

        ce_ids = {
            result["chunk_id"]
            for result in cross_encoder_results
        }

        common_ids = rrf_ids.intersection(ce_ids)

        print("\nCOMPARISON SUMMARY")
        print("-" * 75)

        print("BM25 candidates:", len(bm25_results))
        print("Semantic candidates:", len(semantic_results))
        print("Unique combined candidates:", len(candidates))
        print("RRF results:", len(rrf_results))
        print("Cross-Encoder results:", len(cross_encoder_results))
        print("Common results:", len(common_ids))
        print("RRF-only results:", len(rrf_ids - ce_ids))
        print("Cross-Encoder-only results:", len(ce_ids - rrf_ids))

        print("\n" + "-" * 75)

    print("\n" + "=" * 75)
    print("CROSS-ENCODER VS RRF EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
