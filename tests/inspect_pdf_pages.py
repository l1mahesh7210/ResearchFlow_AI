import pymupdf

pdf_path = "data/uploads/s12599-023-00834-7.pdf"

doc = pymupdf.open(pdf_path)

print("TOTAL PDF PAGES:", len(doc))

for page_number in range(10, len(doc)):
    page = doc[page_number]
    text = page.get_text("text", sort=True)

    print("\n" + "=" * 70)
    print(f"PDF PAGE: {page_number + 1}")
    print("=" * 70)

    print(text[:1800])

    if "reference" in text.lower() or "bibliography" in text.lower():
        print("\n>>> REFERENCE-RELATED WORD FOUND ON THIS PAGE")

doc.close()