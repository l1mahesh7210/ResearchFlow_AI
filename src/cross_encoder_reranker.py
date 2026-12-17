
from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def load_cross_encoder(
    model_name=DEFAULT_RERANKER_MODEL
):
    """
    Load a pretrained Cross-Encoder model.
    """

    model = CrossEncoder(model_name)

    return model


def rerank_results(
    query,
    candidates,
    reranker,
    top_k=5
):
    """
    Rerank retrieved passages using Cross-Encoder scores.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not candidates:
        return []

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    # Prepare question-passage pairs.
    pairs = [
        [query, candidate["text"]]
        for candidate in candidates
    ]

    # Predict relevance scores.
    scores = reranker.predict(pairs)

    # Attach scores to copied candidate dictionaries.
    reranked_results = []

    for candidate, score in zip(candidates, scores):

        result = candidate.copy()

        result["cross_encoder_score"] = float(score)

        reranked_results.append(result)

    # Sort from highest relevance to lowest.
    reranked_results.sort(
        key=lambda result: result["cross_encoder_score"],
        reverse=True
    )

    # Keep only the requested number of results.
    final_results = reranked_results[:top_k]

    # Assign final ranks.
    for rank, result in enumerate(final_results, start=1):
        result["rank"] = rank

    return final_results
