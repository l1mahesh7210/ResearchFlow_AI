from pathlib import Path
import pymupdf

from src.pdf_processor import extract_pdf, extract_page_blocks


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "uploads"
    / "s12599-023-00834-7.pdf"
)


print("=" * 70)
print("EXTRACTION END-MATTER DIAGNOSTIC")
print("=" * 70)


# --------------------------------------------------
# PART 1: Inspect the original PDF blocks on page 13
# --------------------------------------------------

print("\nPART 1: ORIGINAL PDF BLOCKS — PAGE 13")
print("-" * 70)

document = pymupdf.open(PDF_PATH)

page = document[12]

blocks = extract_page_blocks(page)

for number, block in enumerate(blocks, start=1):
    print(f"\nBLOCK {number}")
    print("-" * 40)
    print(block["text"][:1000])


document.close()


# --------------------------------------------------
# PART 2: Inspect the output of extract_pdf()
# --------------------------------------------------

print("\n\nPART 2: CLEANED EXTRACTION — PAGE 13")
print("-" * 70)

pages = extract_pdf(PDF_PATH)

page_13 = next(
    (
        page for page in pages
        if page["page_number"] == 13
    ),
    None
)

if page_13 is None:
    print("Page 13 was not included in extracted output.")
else:
    print("Extracted text length:", len(page_13["text"]))

    print("\nLAST 2000 CHARACTERS:")
    print(page_13["text"][-2000:])


print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETED")
print("=" * 70)