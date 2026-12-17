
import re
from rank_bm25 import BM25Okapi


def tokenize_text(text):
    """
    Convert text into lowercase word tokens.

    Example:
    "Generative AI creates new content!"
    becomes:
    ["generative", "ai", "creates", "new", "content"]
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def build_bm25_index(chunks):
    """
    Build a BM25 keyword-search index from document chunks.
    """

    if not chunks:
        raise ValueError("Chunks cannot be empty.")

    tokenized_chunks = []

    for chunk in chunks:

        if "text" not in chunk:
            raise ValueError("Every chunk must contain a text field.")

        tokens = tokenize_text(chunk["text"])

        if not tokens:
            raise ValueError("Chunk contains no searchable words.")

        tokenized_chunks.append(tokens)

    bm25 = BM25Okapi(tokenized_chunks)

    return bm25


def search_keyword_chunks(query, bm25, chunks, top_k=5):
    """
    Search document chunks using BM25 keyword relevance.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if len(chunks) == 0:
        raise ValueError("Chunks cannot be empty.")

    query_tokens = tokenize_text(query)

    if not query_tokens:
        raise ValueError("Query contains no searchable words.")

    scores = bm25.get_scores(query_tokens)

    ranked_positions = sorted(
        range(len(scores)),
        key=lambda position: scores[position],
        reverse=True
    )

    results = []

    for position in ranked_positions[:top_k]:

        chunk = chunks[position]

        result = {
            "rank": len(results) + 1,
            "bm25_score": float(scores[position]),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "chunk_number": chunk["chunk_number"],
            "text": chunk["text"]
        }

        results.append(result)

    return results
