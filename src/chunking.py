
from src.text_cleaner import clean_text


def create_chunks(pages, chunk_size=150, overlap=30):
    """
    Split extracted PDF pages into overlapping word-based chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    all_chunks = []

    for page in pages:

        text = clean_text(page["text"])
        words = text.split()

        start = 0
        chunk_number = 1

        while start < len(words):

            end = start + chunk_size
            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                chunk = {
                    "chunk_id": (
                        f'{page["source"]}_'
                        f'page_{page["page_number"]}_'
                        f'chunk_{chunk_number}'
                    ),
                    "source": page["source"],
                    "page_number": page["page_number"],
                    "chunk_number": chunk_number,
                    "text": chunk_text,
                    "word_count": len(chunk_words)
                }

                all_chunks.append(chunk)

            chunk_number += 1
            start += chunk_size - overlap

    return all_chunks
