
from sentence_transformers import SentenceTransformer
from pathlib import Path
import json


# Load the embedding model
def load_embedding_model(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
):

    print("\nLoading embedding model...")

    model = SentenceTransformer(model_name)

    print("Embedding model loaded successfully!")

    print("Model:", model_name)
    print("Maximum sequence length:", model.max_seq_length)

    return model


# Generate embeddings
def generate_embeddings(chunks, model=None):

    if not chunks:
        raise ValueError("No chunks provided.")

    # Load model if not already loaded
    if model is None:
        model = load_embedding_model()

    # Extract text from chunks
    texts = []

    for chunk in chunks:

        if not isinstance(chunk.get("text"), str):
            raise ValueError("Invalid chunk text.")

        if not chunk["text"].strip():
            raise ValueError("Empty chunk text found.")

        texts.append(chunk["text"])

    print("\nGenerating embeddings...")

    # Convert text into numerical vectors
    vectors = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Combine vectors with original metadata
    embedding_records = []

    for chunk, vector in zip(chunks, vectors):

        record = {
            **chunk,
            "embedding": vector.tolist()
        }

        embedding_records.append(record)

    print("\nEmbedding generation completed!")

    print("Total embeddings:", len(embedding_records))
    print("Vector dimensions:", vectors.shape[1])

    return {
        "model_name": model.model_card_data.base_model
        if getattr(model, "model_card_data", None)
        else "sentence-transformers/all-MiniLM-L6-v2",

        "total_embeddings": len(embedding_records),

        "embedding_dimension": int(vectors.shape[1]),

        "embeddings": embedding_records
    }


# Save embeddings into JSON
def save_embeddings(embedding_data, output_path):

    output_path = Path(output_path)

    # Create folder automatically
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save embedding data
    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            embedding_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbeddings saved successfully!")
    print("Location:", output_path)


def inspect_token_lengths(chunks, model):

    print("\nTOKEN LENGTH ANALYSIS")
    print("-" * 50)

    max_length = model.max_seq_length

    total_chunks = len(chunks)
    exceeding_chunks = []

    token_lengths = []

    for chunk in chunks:

        # Tokenize without truncation
        tokens = model.tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(tokens["input_ids"])

        token_lengths.append(token_count)

        if token_count > max_length:

            exceeding_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "token_count": token_count
            })

    print("Total Chunks:", total_chunks)
    print("Maximum Model Length:", max_length)
    print("Longest Chunk:", max(token_lengths))
    print("Shortest Chunk:", min(token_lengths))

    print(
        "Chunks Exceeding Limit:",
        len(exceeding_chunks)
    )

    if exceeding_chunks:

        print("\nCHUNKS EXCEEDING MODEL LIMIT")

        for chunk in exceeding_chunks[:10]:

            print(
                chunk["chunk_id"],
                "Tokens:",
                chunk["token_count"]
            )

    else:

        print("\nAll chunks fit within model limits!")

    return exceeding_chunks