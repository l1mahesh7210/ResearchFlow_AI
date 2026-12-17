from pathlib import Path
import json

import faiss
import numpy as np

from src.embedding_generator import load_embedding_model

def merge_overlapping_chunks(chunks):
    """
    Merge consecutive chunks and remove duplicated overlapping words.
    """

    if not chunks:
        return ""

    merged_words = chunks[0]["text"].split()
    previous_words = merged_words.copy()

    for chunk in chunks[1:]:

        current_words = chunk["text"].split()

        overlap = 0

        max_overlap = min(
            len(previous_words),
            len(current_words)
        )

        # Find the largest matching overlap.
        for size in range(max_overlap, 0, -1):

            previous_part = [
                word.casefold()
                for word in previous_words[-size:]
            ]

            current_part = [
                word.casefold()
                for word in current_words[:size]
            ]

            if previous_part == current_part:
                overlap = size
                break

        # Add only the words that are not duplicated.
        merged_words.extend(current_words[overlap:])

        previous_words = current_words

    return " ".join(merged_words)


def merge_search_contexts(search_results):
    """
    Combine context from multiple semantic search results.

    Removes duplicate chunks and preserves document order.
    Separates nonconsecutive chunks, pages and documents.
    """

    unique_chunks = {}

    # Collect chunks from every search result.
    for result in search_results:

        for chunk in result["context_chunks"]:

            key = (
                chunk["source"],
                chunk["page_number"],
                int(chunk["chunk_number"])
            )

            # Keep only one copy of each chunk.
            if key not in unique_chunks:
                unique_chunks[key] = chunk

    # Sort chunks by source, page and chunk number.
    sorted_chunks = sorted(
        unique_chunks.values(),
        key=lambda item: (
            item["source"],
            item["page_number"],
            int(item["chunk_number"])
        )
    )

    # Group chunks from the same document and page.
    page_groups = {}

    for chunk in sorted_chunks:

        key = (
            chunk["source"],
            chunk["page_number"]
        )

        if key not in page_groups:
            page_groups[key] = []

        page_groups[key].append(chunk)

    expanded_sections = []

    # Merge consecutive chunks within each page.
    for page_chunks in page_groups.values():

        current_group = []

        for chunk in page_chunks:

            if current_group:

                previous_number = int(
                    current_group[-1]["chunk_number"]
                )

                current_number = int(chunk["chunk_number"])

                # Start a new section when there is a gap.
                if current_number != previous_number + 1:

                    expanded_sections.append(
                        merge_overlapping_chunks(current_group)
                    )

                    current_group = []

            current_group.append(chunk)

        if current_group:

            expanded_sections.append(
                merge_overlapping_chunks(current_group)
            )

    expanded_text = "\n\n".join(expanded_sections)

    return {
        "context_chunks": sorted_chunks,
        "expanded_text": expanded_text
    }

def load_search_resources(index_path, metadata_path):
    """Load FAISS index and corresponding chunk metadata."""

    index_path = Path(index_path)
    metadata_path = Path(metadata_path)

    if not index_path.exists():
        raise FileNotFoundError(f"Index not found: {index_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    index = faiss.read_index(str(index_path))

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    print("FAISS index loaded:", index.ntotal)
    print("Metadata loaded:", len(metadata))

    return index, metadata


def expand_chunk_context(chunk, metadata, window=1):
    """
    Expand a matched chunk using nearby chunks from the
    same source and page.

    window=1 includes one previous and one next chunk.
    """

    if window < 0:
        raise ValueError("Window cannot be negative.")

    source = chunk["source"]
    page_number = chunk["page_number"]
    chunk_number = int(chunk["chunk_number"])

    # Create a lookup for chunks from the same PDF and page.
    chunk_lookup = {}

    for item in metadata:

        if (
            item["source"] == source
            and item["page_number"] == page_number
        ):
            item_number = int(item["chunk_number"])
            chunk_lookup[item_number] = item

    # Find available neighboring chunks.
    context_chunks = []

    start_number = max(1, chunk_number - window)
    end_number = chunk_number + window

    for number in range(start_number, end_number + 1):

        if number in chunk_lookup:
            context_chunks.append(chunk_lookup[number])

    # Arrange chunks in their original document order.
    context_chunks.sort(
        key=lambda item: int(item["chunk_number"])
    )

    # Combine the text from neighboring chunks.
    expanded_text =  merge_overlapping_chunks(context_chunks)

    return {
        "context_chunks": context_chunks,
        "expanded_text": expanded_text
    }


def search_similar_chunks(
    query,
    model,
    index,
    metadata,
    top_k=5,
    context_window=1
):
    """Find similar chunks and expand their surrounding context."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if context_window < 0:
        raise ValueError("context_window cannot be negative.")

    if index.ntotal == 0:
        raise ValueError("FAISS index is empty.")

    if index.ntotal != len(metadata):
        raise ValueError("Index and metadata counts do not match.")

    # Convert the user's question into an embedding.
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # FAISS requires float32 vectors.
    query_vector = np.asarray(
        query_vector,
        dtype=np.float32
    )

    # Search for the closest vectors.
    actual_k = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_vector,
        actual_k
    )

    results = []

    for score, position in zip(scores[0], indices[0]):

        if position < 0:
            continue

        chunk = metadata[int(position)]

        # Expand the matched chunk with nearby context.
        expanded_context = expand_chunk_context(
            chunk,
            metadata,
            window=context_window
        )

        results.append({
            "rank": len(results) + 1,
            "similarity_score": float(score),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "chunk_number": chunk["chunk_number"],
            "text": chunk["text"],
            "context_chunks": expanded_context["context_chunks"],
            "expanded_text": expanded_context["expanded_text"]
        })

    return results


def filter_search_results(results, threshold=0.50):
    """
    Remove search results with similarity scores
    below the specified threshold.
    """

    if not -1.0 <= threshold <= 1.0:
        raise ValueError(
            "Threshold must be between -1.0 and 1.0."
        )

    filtered_results = []

    for result in results:

        score = result["similarity_score"]

        if score >= threshold:
            filtered_results.append(result)

    return filtered_results



def display_search_results(results):
    """Display retrieved chunks and their expanded context."""

    print("\nSEMANTIC SEARCH RESULTS")
    print("=" * 70)

    if not results:
        print("No relevant chunks found.")
        return

    for result in results:

        print(f"\nRank: {result['rank']}")

        print(
            f"Similarity: "
            f"{result['similarity_score']:.4f}"
        )

        print(f"Page: {result['page_number']}")
        print(f"Chunk ID: {result['chunk_id']}")

        print("\nMATCHED CHUNK:")
        print("-" * 70)
        print(result["text"])

        print("\nEXPANDED CONTEXT:")
        print("-" * 70)

        context_chunks = result.get("context_chunks", [])

        included_chunks = []

        for chunk in context_chunks:

            if isinstance(chunk, dict):

                chunk_label = (
                    chunk.get("chunk_id")
                    or chunk.get("id")
                    or chunk.get("page_number")
                    or chunk.get("text")
                    or str(chunk)
                )

                included_chunks.append(str(chunk_label))

            else:
                included_chunks.append(str(chunk))

        print(
            "Included chunks:",
            ", ".join(included_chunks)
        )

        print(result.get("expanded_text", ""))

        print("=" * 70)


def search_with_merged_context(
    query,
    model,
    index,
    metadata,
    top_k=5,
    candidate_k=10,
    context_window=1,
    threshold=0.50
):
    """
    Search for relevant chunks and combine their
    expanded contexts into one document context.
    """

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be greater than or equal to top_k."
        )

    # Step 1: Retrieve more candidate chunks.
    candidates = search_similar_chunks(
        query=query,
        model=model,
        index=index,
        metadata=metadata,
        top_k=candidate_k,
        context_window=context_window
    )

    # Step 2: Filter candidates by similarity.
    filtered_results = filter_search_results(
        candidates,
        threshold=threshold
    )

    # Step 3: Keep only the best top_k results.
    selected_results = filtered_results[:top_k]

    # Step 4: Merge contexts from selected results.
    merged_context = merge_search_contexts(
        selected_results
    )

    # Step 5: Return individual results and merged context.
    return {
        "query": query,
        "candidate_count": len(candidates),
        "filtered_count": len(filtered_results),
        "selected_count": len(selected_results),
        "results": selected_results,
        "context_chunks": merged_context["context_chunks"],
        "merged_context": merged_context["expanded_text"]
    }



def search_with_mmr(
    query,
    model,
    index,
    metadata,
    top_k=5,
    candidate_k=10,
    context_window=1,
    threshold=0.50,
    lambda_mult=0.7
):
    """
    Retrieve diverse and relevant chunks using
    Maximal Marginal Relevance (MMR).
    """

    # Validate inputs.
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be greater than or equal to top_k."
        )

    if candidate_k > index.ntotal:
        raise ValueError(
            "candidate_k cannot exceed the total number of indexed vectors."
        )

    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1.")

    if index.ntotal != len(metadata):
        raise ValueError("FAISS index and metadata count mismatch.")

    # Retrieve initial candidates using semantic search.
    candidates = search_similar_chunks(
        query=query,
        model=model,
        index=index,
        metadata=metadata,
        top_k=candidate_k,
        context_window=context_window
    )

    # Remove candidates below the relevance threshold.
    filtered_candidates = filter_search_results(
        candidates,
        threshold=threshold
    )

    if not filtered_candidates:
        return {
            "query": query,
            "candidate_count": len(candidates),
            "filtered_count": 0,
            "selected_count": 0,
            "results": [],
            "context_chunks": [],
            "merged_context": ""
        }

    # Map each chunk ID to its FAISS index position.
    metadata_positions = {
        record["chunk_id"]: position
        for position, record in enumerate(metadata)
    }

    # Store candidate vectors.
    candidate_vectors = {}

    for candidate in filtered_candidates:

        chunk_id = candidate["chunk_id"]

        if chunk_id not in metadata_positions:
            raise ValueError(
                f"Chunk metadata not found: {chunk_id}"
            )

        position = metadata_positions[chunk_id]

        vector = index.reconstruct(position)

        candidate_vectors[chunk_id] = np.asarray(
            vector,
            dtype=np.float32
        )

    # MMR selection.
    selected_candidates = []
    selected_vectors = []

    remaining_candidates = filtered_candidates.copy()

    while remaining_candidates and len(selected_candidates) < top_k:

        best_candidate = None
        best_vector = None
        best_mmr_score = float("-inf")

        for candidate in remaining_candidates:

            chunk_id = candidate["chunk_id"]

            candidate_vector = candidate_vectors[chunk_id]

            # Relevance to the original query.
            relevance = candidate["similarity_score"]

            # Similarity to already selected chunks.
            if selected_vectors:

                redundancy = max(
                    float(np.dot(candidate_vector, selected_vector))
                    for selected_vector in selected_vectors
                )

            else:
                redundancy = 0.0

            # Calculate MMR score.
            mmr_score = (
                lambda_mult * relevance
                - (1 - lambda_mult) * redundancy
            )

            if mmr_score > best_mmr_score:

                best_mmr_score = mmr_score
                best_candidate = candidate
                best_vector = candidate_vector

        # Save the best candidate.
        selected_result = best_candidate.copy()
        selected_result["rank"] = len(selected_candidates) + 1
        selected_result["mmr_score"] = float(best_mmr_score)

        selected_candidates.append(selected_result)
        selected_vectors.append(best_vector)

        remaining_candidates.remove(best_candidate)

    # Merge the context of selected chunks.
    merged_context = merge_search_contexts(selected_candidates)

    return {
        "query": query,
        "candidate_count": len(candidates),
        "filtered_count": len(filtered_candidates),
        "selected_count": len(selected_candidates),
        "results": selected_candidates,
        "context_chunks": merged_context["context_chunks"],
        "merged_context": merged_context["expanded_text"]
    }
