
import json
from pathlib import Path


def save_chunks(chunks, output_path):

    # Convert output path into Path object
    output_path = Path(output_path)

    # Create parent folder if it does not exist
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prepare data for JSON storage
    data = {
        "total_chunks": len(chunks),
        "chunks": chunks
    }

    # Save chunks into JSON file
    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Chunks successfully saved to: {output_path}")


def load_chunks(input_path):

    input_path = Path(input_path)

    # Check whether file exists
    if not input_path.exists():
        raise FileNotFoundError(
            f"JSON file not found: {input_path}"
        )

    # Read JSON file
    with open(input_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    # Extract chunks
    chunks = data["chunks"]

    print(f"Chunks successfully loaded: {len(chunks)}")

    return chunks
