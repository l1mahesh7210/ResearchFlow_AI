
from pathlib import Path
import json

import faiss
import numpy as np


# =========================================================
# STEP 1 - LOAD EMBEDDING DATA
# =========================================================

def load_embedding_data(input_path):
    """
    Load saved embedding data from JSON.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Embedding file not found: {input_path}"
        )

    with open(input_path, "r", encoding="utf-8") as file:
        embedding_data = json.load(file)

    records = embedding_data.get("embeddings", [])

    if not records:
        raise ValueError("No embeddings found.")

    print("Embeddings loaded:", len(records))

    return embedding_data


# =========================================================
# STEP 2 - BUILD FAISS INDEX
# =========================================================

def build_faiss_index(embedding_data):
    """
    Build a FAISS index using cosine similarity.

    Embeddings must already be normalized.
    IndexFlatIP performs inner-product similarity search.
    """

    records = embedding_data["embeddings"]

    if not records:
        raise ValueError("Embeddings must not be empty.")

    expected_dimension = embedding_data["embedding_dimension"]

    if (
        not isinstance(expected_dimension, int)
        or isinstance(expected_dimension, bool)
        or expected_dimension <= 0
    ):
        raise ValueError("Invalid embedding dimension.")

    vectors = []

    for record in records:

        vector = record.get("embedding")

        if not isinstance(vector, list):
            raise ValueError("Invalid embedding vector.")

        # Validate dimensions before NumPy conversion.
        if len(vector) != expected_dimension:
            raise ValueError("Embedding dimension mismatch.")

        vectors.append(vector)

    # Convert vectors into NumPy float32 format.
    try:
        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "Invalid embedding values."
        ) from error

    if vectors.ndim != 2:
        raise ValueError(
            "Embeddings must be a 2D array."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embeddings contain invalid values."
        )

    # Final dimension verification.
    if vectors.shape[1] != expected_dimension:
        raise ValueError(
            "Embedding dimension mismatch."
        )

    # Check that vectors are normalized.
    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4
    ):
        raise ValueError(
            "Embeddings are not normalized."
        )

    # Create FAISS index using inner product.
    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Add all vectors to the index.
    index.add(vectors)

    print("\nFAISS INDEX CREATED")
    print("-" * 40)
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", index.d)
    print("Index type:", type(index).__name__)

    return index


# =========================================================
# STEP 3 - SAVE FAISS INDEX
# =========================================================

def save_faiss_index(index, output_path):
    """
    Save FAISS index to disk.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(output_path)
    )

    print("\nFAISS index saved successfully!")
    print("Location:", output_path)


# =========================================================
# STEP 4 - SAVE CHUNK METADATA
# =========================================================

def save_chunk_metadata(embedding_data, output_path):
    """
    Save chunk information separately from FAISS vectors.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = []

    for record in embedding_data["embeddings"]:

        chunk_metadata = {
            key: value
            for key, value in record.items()
            if key != "embedding"
        }

        metadata.append(chunk_metadata)

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nChunk metadata saved successfully!")
    print("Total metadata records:", len(metadata))
    print("Location:", output_path)


# =========================================================
# STEP 5 - LOAD FAISS INDEX
# =========================================================

def load_faiss_index(input_path):
    """
    Load a previously saved FAISS index.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {input_path}"
        )

    index = faiss.read_index(
        str(input_path)
    )

    return index
