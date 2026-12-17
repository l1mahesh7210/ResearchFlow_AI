
import json

import faiss
import numpy as np
import pytest

from src.vector_database import (
    load_embedding_data,
    build_faiss_index,
    save_faiss_index,
    save_chunk_metadata,
    load_faiss_index,
)


@pytest.fixture
def embedding_data():
    """Create sample normalized embedding data."""

    return {
        "embedding_dimension": 3,
        "embeddings": [
            {
                "chunk_id": "chunk_1",
                "text": "First research paragraph",
                "page_number": 1,
                "embedding": [1.0, 0.0, 0.0],
            },
            {
                "chunk_id": "chunk_2",
                "text": "Second research paragraph",
                "page_number": 2,
                "embedding": [0.0, 1.0, 0.0],
            },
            {
                "chunk_id": "chunk_3",
                "text": "Third research paragraph",
                "page_number": 3,
                "embedding": [0.0, 0.0, 1.0],
            },
        ],
    }


@pytest.fixture
def embedding_file(tmp_path, embedding_data):
    """Create a temporary embedding JSON file."""

    path = tmp_path / "embeddings.json"

    path.write_text(
        json.dumps(embedding_data),
        encoding="utf-8",
    )

    return path


# =========================================================
# 1. LOAD EMBEDDING DATA
# =========================================================

def test_load_embedding_data_success(embedding_file):
    result = load_embedding_data(embedding_file)

    assert len(result["embeddings"]) == 3
    assert result["embedding_dimension"] == 3


def test_load_embedding_data_missing_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_embedding_data(path)


def test_load_embedding_data_empty_embeddings(tmp_path):
    path = tmp_path / "empty.json"

    path.write_text(
        json.dumps({"embeddings": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No embeddings found"):
        load_embedding_data(path)


# =========================================================
# 2. BUILD FAISS INDEX
# =========================================================

def test_build_faiss_index_success(embedding_data):
    index = build_faiss_index(embedding_data)

    assert isinstance(index, faiss.IndexFlatIP)
    assert index.ntotal == 3
    assert index.d == 3


def test_build_faiss_index_search(embedding_data):
    index = build_faiss_index(embedding_data)

    query = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    scores, indices = index.search(query, 1)

    assert indices[0][0] == 0
    assert scores[0][0] == pytest.approx(1.0)


def test_build_faiss_index_invalid_vector_type(embedding_data):
    embedding_data["embeddings"][0]["embedding"] = "invalid"

    with pytest.raises(ValueError, match="Invalid embedding vector"):
        build_faiss_index(embedding_data)


def test_build_faiss_index_dimension_mismatch(embedding_data):
    embedding_data["embeddings"][0]["embedding"] = [
        1.0, 0.0
    ]

    with pytest.raises(ValueError, match="dimension mismatch"):
        build_faiss_index(embedding_data)


def test_build_faiss_index_non_finite_values(embedding_data):
    embedding_data["embeddings"][0]["embedding"] = [
        float("nan"), 0.0, 1.0
    ]

    with pytest.raises(ValueError, match="invalid values"):
        build_faiss_index(embedding_data)


def test_build_faiss_index_unnormalized_vectors(embedding_data):
    embedding_data["embeddings"][0]["embedding"] = [
        2.0, 0.0, 0.0
    ]

    with pytest.raises(ValueError, match="not normalized"):
        build_faiss_index(embedding_data)


def test_build_faiss_index_empty_records(embedding_data):
    embedding_data["embeddings"] = []

    with pytest.raises(
        ValueError,
        match="Embeddings must not be empty"
    ):
        build_faiss_index(embedding_data)

        
# =========================================================
# 3. SAVE FAISS INDEX
# =========================================================

def test_save_faiss_index_success(embedding_data, tmp_path):
    index = build_faiss_index(embedding_data)

    output_path = tmp_path / "database" / "index.bin"

    save_faiss_index(index, output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


# =========================================================
# 4. SAVE CHUNK METADATA
# =========================================================

def test_save_chunk_metadata_success(embedding_data, tmp_path):
    output_path = tmp_path / "metadata" / "chunks.json"

    save_chunk_metadata(embedding_data, output_path)

    assert output_path.exists()

    metadata = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert len(metadata) == 3
    assert metadata[0]["chunk_id"] == "chunk_1"
    assert "embedding" not in metadata[0]


def test_save_chunk_metadata_preserves_metadata(
    embedding_data,
    tmp_path
):
    output_path = tmp_path / "metadata.json"

    save_chunk_metadata(embedding_data, output_path)

    metadata = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert metadata[1]["text"] == "Second research paragraph"
    assert metadata[1]["page_number"] == 2


# =========================================================
# 5. LOAD FAISS INDEX
# =========================================================

def test_load_faiss_index_success(embedding_data, tmp_path):
    index = build_faiss_index(embedding_data)

    index_path = tmp_path / "index.bin"

    save_faiss_index(index, index_path)

    loaded_index = load_faiss_index(index_path)

    assert loaded_index.ntotal == index.ntotal
    assert loaded_index.d == index.d


def test_load_faiss_index_missing_file(tmp_path):
    path = tmp_path / "missing.bin"

    with pytest.raises(FileNotFoundError):
        load_faiss_index(path)


# =========================================================
# 6. COMPLETE FAISS DATABASE VERIFICATION
# =========================================================

def test_complete_faiss_database_pipeline(
    embedding_data,
    tmp_path
):
    index = build_faiss_index(embedding_data)

    index_path = tmp_path / "faiss_index.bin"
    metadata_path = tmp_path / "chunk_metadata.json"

    save_faiss_index(index, index_path)
    save_chunk_metadata(embedding_data, metadata_path)

    loaded_index = load_faiss_index(index_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert loaded_index.ntotal == 3
    assert loaded_index.d == 3
    assert len(metadata) == loaded_index.ntotal

    query = np.array(
        [[0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    scores, indices = loaded_index.search(query, 1)

    assert indices[0][0] == 1
    assert scores[0][0] == pytest.approx(1.0)
