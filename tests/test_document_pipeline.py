
from pathlib import Path

from src.pdf_processor import extract_pdf
from src.text_cleaner import clean_text
from src.chunking import create_chunks
from src.chunk_validator import validate_chunks
from src.chunk_storage import save_chunks, load_chunks

from src.embedding_generator import (
    load_embedding_model,
    generate_embeddings,
    save_embeddings,
    inspect_token_lengths
)


# STEP 1: Find PDF
print("=" * 50)
print("RESEARCHFLOW AI - DOCUMENT PROCESSING")
print("=" * 50)

pdf_folder = Path("data/uploads")
pdf_files = list(pdf_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF file found in data/uploads.")
    raise SystemExit

pdf_path = pdf_files[0]

print("\nPDF:", pdf_path.name)


# STEP 2: Extract PDF text
pages = extract_pdf(pdf_path)

print("\nPAGE 1 TEXT INSPECTION")
print("-" * 60)

page_one_text = pages[0]["text"]

print("\nFIRST 2500 CHARACTERS:")
print(page_one_text[:2500])

print("\nLAST 1500 CHARACTERS:")
print(page_one_text[-1500:])

print("\n" + "=" * 60)
print("\nTotal Pages Extracted:", len(pages))

readable_pages = [
    page for page in pages
    if page.get("text", "").strip()
]

print("Pages Containing Text:", len(readable_pages))


# STEP 3: Create chunks
chunks = create_chunks(
    pages,
    chunk_size=70,
    overlap=15
)

print("\nTotal Chunks:", len(chunks))


# STEP 4: Validate chunks
print("\nCHUNK VALIDATION")
print("-" * 50)

validation = validate_chunks(chunks)

print("Validation Status:", validation["valid"])
print("Total Chunks:", validation["total_chunks"])

if not validation["valid"]:
    print("Validation Errors:", validation["errors"])
    raise SystemExit

print("All chunks passed validation!")


# STEP 5: Save chunks
print("\nCHUNK STORAGE")
print("-" * 50)

output_path = Path("data/processed/chunks.json")

save_chunks(chunks, output_path)

# STEP 6: Load chunks
loaded_chunks = load_chunks(output_path)

print("Chunks successfully loaded:", len(loaded_chunks))

if loaded_chunks != chunks:
    print("Chunk storage verification failed!")
    raise SystemExit

print("Chunk storage verification successful!")


# STEP 7: Load embedding model
model = load_embedding_model()


# STEP 8: Inspect token lengths
exceeding_chunks = inspect_token_lengths(
    loaded_chunks,
    model
)


# STEP 9: Generate embeddings only if chunks fit
if exceeding_chunks:

    print("\nEmbedding generation stopped.")
    print("Some chunks exceed the model token limit.")
    print("We need to adjust chunk size first.")

else:

    embedding_data = generate_embeddings(
        loaded_chunks,
        model=model
    )

    # STEP 10: Save embeddings
    embedding_path = Path("data/processed/embeddings.json")

    save_embeddings(
        embedding_data,
        embedding_path
    )

    print("\nEmbedding verification")
    print("-" * 50)

    print(
        "Total Embeddings:",
        embedding_data["total_embeddings"]
    )

    print(
        "Vector Dimensions:",
        embedding_data["embedding_dimension"]
    )

    print(
        "First Vector Length:",
        len(embedding_data["embeddings"][0]["embedding"])
    )


print("\n" + "=" * 50)
print("DOCUMENT PROCESSING COMPLETED")
print("=" * 50)
