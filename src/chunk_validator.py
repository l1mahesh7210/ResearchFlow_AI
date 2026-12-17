
def validate_chunks(chunks):

    errors = []

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list.")

    if not chunks:
        errors.append("No chunks generated.")
        return {
            "valid": False,
            "total_chunks": 0,
            "errors": errors
        }

    required_fields = [
        "chunk_id",
        "source",
        "page_number",
        "chunk_number",
        "text",
        "word_count"
    ]

    chunk_ids = set()

    for index, chunk in enumerate(chunks):

        # Check dictionary
        if not isinstance(chunk, dict):
            errors.append(
                f"Chunk {index} is not a dictionary."
            )
            continue

        # Check required fields
        for field in required_fields:
            if field not in chunk:
                errors.append(
                    f"Chunk {index} missing {field}."
                )

        if not all(field in chunk for field in required_fields):
            continue

        # Check unique IDs
        chunk_id = chunk["chunk_id"]

        if chunk_id in chunk_ids:
            errors.append(
                f"Duplicate chunk ID: {chunk_id}"
            )

        chunk_ids.add(chunk_id)

        # Check text
        if not isinstance(chunk["text"], str) or not chunk["text"].strip():
            errors.append(
                f"Chunk {index} has empty or invalid text."
            )
            continue

        # Check word count
        actual_count = len(chunk["text"].split())

        if chunk["word_count"] != actual_count:
            errors.append(
                f"Chunk {index} word count mismatch."
            )

        # Check page number
        if not isinstance(chunk["page_number"], int) or chunk["page_number"] < 1:
            errors.append(
                f"Chunk {index} has invalid page number."
            )

        # Check chunk number
        if not isinstance(chunk["chunk_number"], int) or chunk["chunk_number"] < 1:
            errors.append(
                f"Chunk {index} has invalid chunk number."
            )

    return {
        "valid": len(errors) == 0,
        "total_chunks": len(chunks),
        "errors": errors
    }
