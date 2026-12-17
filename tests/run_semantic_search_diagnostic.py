import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.embedding_generator import load_embedding_model

from src.semantic_search import (
    load_search_resources,
    search_similar_chunks,
    display_search_results
)


# STEP 1: Load FAISS index and metadata

index_path = Path("data/processed/faiss_index.bin")

metadata_path = Path("data/processed/chunk_metadata.json")

index, metadata = load_search_resources(
    index_path,
    metadata_path
)


# STEP 2: Load embedding model

model = load_embedding_model()


# STEP 3: Ask a question

questions = [
    "What are the main contributions and findings of this research paper?",

    "How do the authors conceptualize generative AI at the model, system, and application levels?",

    "What future research directions do the authors propose for the BISE community?"
]
# print("\nUSER QUESTION:")
# print(query)


# STEP 4: Search relevant chunks

for question_number, query in enumerate(questions, start=1):

    print("\n" + "=" * 70)
    print(f"QUESTION {question_number}")
    print("=" * 70)

    print("\nUSER QUESTION:")
    print(query)

    results = search_similar_chunks(
        query,
        model,
        index,
        metadata,
        top_k=10
    ) 


    # STEP 5: Display results

    display_search_results(results)

print("\nSEMANTIC SEARCH COMPLETED SUCCESSFULLY!")
