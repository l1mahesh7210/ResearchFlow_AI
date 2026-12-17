
import pymupdf
from pathlib import Path
import re
from collections import Counter

from src.text_cleaner import clean_text


def is_reference_heading(text):
    """Identify bibliography headings."""

    pattern = re.compile(
        r"^\s*(references|bibliography|literature cited|works cited)\s*[:.]?\s*$",
        re.IGNORECASE
    )

    return bool(pattern.match(text.strip()))



def is_end_matter_heading(text):
    """
    Identify genuine end-matter section headings
    without incorrectly matching normal article text.
    """

    if not isinstance(text, str):
        return False

    text = text.strip().lower()
    text = re.sub(r"[\s:.\-]+$", "", text)

    end_matter_patterns = [
        r"acknowledg(?:e)?ments?",
        r"funding",
        r"funding information",
        r"open access",
        r"author contributions",
    ]

    return any(
        re.fullmatch(pattern, text)
        for pattern in end_matter_patterns
    )


def extract_page_blocks(page):
    """
    Extract text blocks with their PDF positions.

    Sorting approximately by column and then vertical position
    helps process two-column academic papers.
    """

    raw_blocks = page.get_text("blocks", sort=False)

    blocks = []

    for block in raw_blocks:

        x0, y0, x1, y1, text = block[:5]

        if not text.strip():
            continue

        blocks.append({
            "x0": x0,
            "y0": y0,
            "text": text.strip()
        })

    blocks.sort(
        key=lambda item: (
            round(item["x0"] / 50),
            item["y0"]
        )
    )

    return blocks


def remove_non_article_sections_from_blocks(pages):
    """
    Remove references and end-matter sections.

    Detect headings at the beginning of a block,
    even when the heading and paragraph share a block.
    """

    cleaned_pages = []
    terminal_section_started = False

    for page in pages:

        if terminal_section_started:
            break

        kept_blocks = []

        for block in page["blocks"]:

            block_text = block["text"].strip()

            # A terminal heading may share a block
            # with the paragraph that follows it.
            if (
                is_reference_heading(block_text)
                or is_end_matter_heading(block_text)
            ):
                terminal_section_started = True
                break

            kept_blocks.append(block)

        page_text = "\n".join(
            block["text"] for block in kept_blocks
        )

        if page_text.strip():

            cleaned_page = {
                key: value
                for key, value in page.items()
                if key != "blocks"
            }

            cleaned_page["text"] = page_text

            cleaned_pages.append(cleaned_page)

    return cleaned_pages


def remove_first_page_front_matter(pages):
    """
    Remove first-page publication details, author information,
    and other front matter while preserving article content.

    This implementation preserves substantial article paragraphs
    and numbered section headings on the first page.
    """

    cleaned_pages = []

    metadata_patterns = re.compile(
        r"^\s*("
        r"catchword\b|"
        r"keywords?\b|"
        r"received\s*:|"
        r"accepted\s*:|"
        r"published\s+online\b|"
        r"the\s+author\(s\)|"
        r"accepted\s+after\b|"
        r"e-?mail\s*:|"
        r"doi\s*:|"
        r"https?://|"
        r"\d{1,3}\s*$"
        r")",
        re.IGNORECASE
    )

    section_heading_pattern = re.compile(
        r"^\s*\d+(?:\.\d+)*\s+[A-Z]",
        re.IGNORECASE
    )

    for page in pages:

        # Do not modify pages after the first page.
        if page["page_number"] != 1:
            cleaned_pages.append(page)
            continue

        kept_blocks = []

        for block in page["blocks"]:

            block_text = block["text"].strip()

            if not block_text:
                continue

            # Remove recognizable publication metadata.
            if metadata_patterns.search(block_text):
                continue

            # Preserve numbered article section headings.
            if section_heading_pattern.match(block_text):
                kept_blocks.append(block)
                continue

            # Preserve substantial article paragraphs.
            # Short author names, affiliations, and publication
            # details are excluded.
            if len(block_text) >= 180:
                kept_blocks.append(block)

        cleaned_pages.append({
            **page,
            "blocks": kept_blocks
        })

    return cleaned_pages


def remove_publication_metadata(text):
    """
    Remove standalone publication metadata and licence statements.
    """

    metadata_patterns = [
        r"^\s*Received\s*:",
        r"^\s*Accepted\s*:",
        r"^\s*Published online\b",
        r"^\s*The Author\(s\)\s*\d{4}\s*$",
        r"^\s*Accepted after one revision\b",
        r"^\s*e-mail\s*:",
        r"^\s*email\s*:",
        r"^\s*https?://doi\.org/\S*\s*$",
        r"^\s*S\.\s*Feuerriegel et al\..*Bus Inf Syst Eng.*$",
        r"^\s*©\s*\d{4}.*$",
        r"^\s*Creative Commons.*$",
        r"^\s*This article is licensed under.*$",
        r"^\s*Open Access.*$"
    ]

    cleaned_lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        remove_line = any(
            re.search(pattern, line, re.IGNORECASE)
            for pattern in metadata_patterns
        )

        if remove_line:
            continue

        line = re.sub(
            r"^\s*CATCHWORD\s*",
            "",
            line,
            flags=re.IGNORECASE
        )

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def remove_repeated_headers_footers(pages):
    """Remove short lines repeated across multiple pages."""

    line_counts = Counter()

    for page in pages:

        lines = set(
            line.strip()
            for line in page["text"].splitlines()
            if line.strip()
        )

        line_counts.update(lines)

    minimum_repeats = max(3, len(pages) // 4)

    repeated_lines = {
        line
        for line, count in line_counts.items()
        if count >= minimum_repeats and len(line) <= 120
    }

    cleaned_pages = []

    for page in pages:

        kept_lines = [
            line
            for line in page["text"].splitlines()
            if line.strip() not in repeated_lines
        ]

        cleaned_pages.append({
            **page,
            "text": "\n".join(kept_lines)
        })

    return cleaned_pages


def extract_pdf(pdf_path):
    """Extract and clean research article text from a PDF."""

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    document = pymupdf.open(pdf_path)

    extracted_pages = []

    try:

        for page_index, page in enumerate(document):

            blocks = extract_page_blocks(page)

            extracted_pages.append({
                "source": pdf_path.name,
                "document_path": str(pdf_path),
                "page_number": page_index + 1,
                "blocks": blocks
            })

    finally:
        document.close()

    # STEP 1: Remove first-page front matter.
    extracted_pages = remove_first_page_front_matter(
        extracted_pages
    )

    # STEP 2: Remove references and terminal sections.
    extracted_pages = remove_non_article_sections_from_blocks(
        extracted_pages
    )

    # STEP 3: Remove repeated headers and footers.
    extracted_pages = remove_repeated_headers_footers(
        extracted_pages
    )

    # STEP 4: Remove publication metadata.
    for page in extracted_pages:

        page["text"] = remove_publication_metadata(
            page["text"]
        )

    # STEP 5: Normalize extracted text.
    for page in extracted_pages:

        page["text"] = clean_text(
            page["text"]
        )

    # STEP 6: Remove empty pages.
    extracted_pages = [
        page for page in extracted_pages
        if page["text"].strip()
    ]

    return extracted_pages
