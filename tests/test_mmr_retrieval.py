
from src.semantic_search import (
    load_search_resources,
    search_similar_chunks,
    search_with_mmr
)

from src.embedding_generator import load_embedding_model


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INDEX_PATH = "data/processed/faiss_index.bin"

METADATA_PATH = "data/processed/chunk_metadata.json"

QUESTIONS = [
    "What is generative AI?",
    "What are the opportunities and risks of generative AI?",
    "How does generative AI differ from traditional AI?"
]

LAMBDA_VALUES = [0.9, 0.7, 0.5]

TOP_K = 5

CANDIDATE_K = 10

SIMILARITY_THRESHOLD = 0.50

CONTEXT_WINDOW = 1


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

def display_results(title, results):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    if not results:
        print("No results found.")
        return

    for result in results:

        print("\nRank:", result["rank"])

        print(
            "Similarity:",
            round(result["similarity_score"], 4)
        )

        if "mmr_score" in result:

            print(
                "MMR Score:",
                round(result["mmr_score"], 4)
            )

        print(
            "Page:",
            result["page_number"],
            "| Chunk:",
            result["chunk_number"]
        )

        print("\nText preview:")

        print(result["text"][:350])

        print("-" * 60)


# --------------------------------------------------
# RETRIEVAL COMPARISON
# --------------------------------------------------

def compare_retrieval(query, model, index, metadata):

    print("\n" + "#" * 70)
    print("QUERY:", query)
    print("#" * 70)

    # ----------------------------------------------
    # ORIGINAL SEMANTIC SEARCH
    # ----------------------------------------------

    original_results = search_similar_chunks(
        query=query,
        model=model,
        index=index,
        metadata=metadata,
        top_k=TOP_K,
        context_window=CONTEXT_WINDOW
    )

    original_pages = {
        result["page_number"]
        for result in original_results
    }

    display_results(
        "ORIGINAL SEMANTIC SEARCH",
        original_results
    )

    print("\nOriginal unique pages:", len(original_pages))
    print("Original page numbers:", sorted(original_pages))

    # ----------------------------------------------
    # MMR EXPERIMENTS
    # ----------------------------------------------

    for lambda_value in LAMBDA_VALUES:

        print("\n\n")
        print("=" * 70)
        print("MMR PARAMETER EXPERIMENT")
        print("Lambda:", lambda_value)
        print("=" * 70)

        mmr_output = search_with_mmr(
            query=query,
            model=model,
            index=index,
            metadata=metadata,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K,
            context_window=CONTEXT_WINDOW,
            threshold=SIMILARITY_THRESHOLD,
            lambda_mult=lambda_value
        )

        mmr_results = mmr_output["results"]

        mmr_pages = {
            result["page_number"]
            for result in mmr_results
        }

        # Display MMR results.
        display_results(
            f"MMR RESULTS - LAMBDA {lambda_value}",
            mmr_results
        )

        # ------------------------------------------
        # COMPARISON SUMMARY
        # ------------------------------------------

        print("\nRETRIEVAL COMPARISON")
        print("-" * 50)

        print(
            "Candidates evaluated:",
            mmr_output["candidate_count"]
        )

        print(
            "Candidates passing threshold:",
            mmr_output["filtered_count"]
        )

        print(
            "Selected results:",
            mmr_output["selected_count"]
        )

        print(
            "Original unique pages:",
            len(original_pages),
            sorted(original_pages)
        )

        print(
            "MMR unique pages:",
            len(mmr_pages),
            sorted(mmr_pages)
        )

        # ------------------------------------------
        # MERGED CONTEXT
        # ------------------------------------------

        print("\nMERGED CONTEXT PREVIEW")
        print("-" * 50)

        print(
            mmr_output["merged_context"][:1200]
        )


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\n")
    print("=" * 70)
    print("RESEARCHFLOW AI - MMR PARAMETER EVALUATION")
    print("=" * 70)

    # Load FAISS index and metadata.
    index, metadata = load_search_resources(
        INDEX_PATH,
        METADATA_PATH
    )

    # Load embedding model.
    print("\nLoading embedding model...")

    model = load_embedding_model()

    print("\nEmbedding model loaded successfully!")

    print("\nTotal indexed chunks:", index.ntotal)

    print("Embedding dimension:", index.d)

    print("\nLambda values:", LAMBDA_VALUES)

    # Test all questions.
    for question_number, query in enumerate(
        QUESTIONS,
        start=1
    ):

        print("\n\n")

        print("*" * 70)
        print("QUESTION", question_number)
        print("*" * 70)

        compare_retrieval(
            query=query,
            model=model,
            index=index,
            metadata=metadata
        )

    print("\n\n")
    print("=" * 70)
    print("MMR PARAMETER EVALUATION COMPLETED")
    print("=" * 70)


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
