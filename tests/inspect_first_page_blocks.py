
import pymupdf
from pathlib import Path

pdf_path = Path("data/uploads/s12599-023-00834-7.pdf")

document = pymupdf.open(pdf_path)

try:
    page = document[0]

    blocks = page.get_text("blocks", sort=False)

    print("\nFIRST PAGE — RAW PDF BLOCKS")
    print("=" * 80)

    for number, block in enumerate(blocks, start=1):

        x0, y0, x1, y1, text = block[:5]

        if not text.strip():
            continue

        print(f"\nBLOCK {number}")
        print("-" * 60)
        print(f"Position: x0={x0:.1f}, y0={y0:.1f}, "
              f"x1={x1:.1f}, y1={y1:.1f}")
        print("Text:")
        print(text.strip())

finally:
    document.close()
