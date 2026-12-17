
import pytest
import pymupdf

from pathlib import Path
from unittest.mock import patch, MagicMock

import src.pdf_processor as pdf


# =========================================================
# TEST FIXTURES
# =========================================================

@pytest.fixture
def sample_blocks():
    return [
        {
            "x0": 50,
            "y0": 100,
            "text": "First research paragraph."
        },
        {
            "x0": 50,
            "y0": 200,
            "text": "Second research paragraph."
        }
    ]


@pytest.fixture
def sample_pages():
    return [
        {
            "source": "paper.pdf",
            "page_number": 1,
            "text": "Research introduction\nMain content"
        },
        {
            "source": "paper.pdf",
            "page_number": 2,
            "text": "Research findings\nMore content"
        }
    ]


# =========================================================
# TEST 1 - REFERENCE HEADING DETECTION
# =========================================================

@pytest.mark.parametrize(
    "heading",
    [
        "References",
        "REFERENCES",
        "Bibliography",
        "Literature Cited",
        "Works Cited",
        "References:",
        "References."
    ]
)
def test_is_reference_heading(heading):
    assert pdf.is_reference_heading(heading) is True


@pytest.mark.parametrize(
    "text",
    [
        "Introduction",
        "Related Work",
        "Research Methodology",
        "References and Results",
        ""
    ]
)
def test_is_not_reference_heading(text):
    assert pdf.is_reference_heading(text) is False


# =========================================================
# TEST 2 - END MATTER HEADING DETECTION
# =========================================================

@pytest.mark.parametrize(
    "heading",
    [
        "Acknowledgement",
        "Acknowledgements",
        "Acknowledgments",
        "Funding",
        "Funding Information",
        "Open Access",
        "Author Contributions"
    ]
)
def test_is_end_matter_heading(heading):
    assert pdf.is_end_matter_heading(heading) is True


@pytest.mark.parametrize(
    "text",
    [
        "Introduction",
        "Results",
        "Discussion",
        "Conclusion",
        "Funding models in generative AI research"
    ]
)
def test_is_not_end_matter_heading(text):
    assert pdf.is_end_matter_heading(text) is False


# =========================================================
# TEST 3 - PDF BLOCK EXTRACTION
# =========================================================

def test_extract_page_blocks():
    page = MagicMock()

    page.get_text.return_value = [
        (50, 200, 300, 220, "Second paragraph", 0, 0),
        (50, 100, 300, 120, "First paragraph", 0, 0),
        (50, 300, 300, 320, "   ", 0, 0)
    ]

    result = pdf.extract_page_blocks(page)

    assert len(result) == 2
    assert result[0]["text"] == "First paragraph"
    assert result[1]["text"] == "Second paragraph"


def test_extract_page_blocks_sorts_columns():
    page = MagicMock()

    page.get_text.return_value = [
        (300, 100, 500, 120, "Right column", 0, 0),
        (50, 200, 250, 220, "Left lower", 0, 0),
        (50, 100, 250, 120, "Left upper", 0, 0)
    ]

    result = pdf.extract_page_blocks(page)

    assert [item["text"] for item in result] == [
        "Left upper",
        "Left lower",
        "Right column"
    ]


def test_extract_page_blocks_removes_empty_blocks():
    page = MagicMock()

    page.get_text.return_value = [
        (50, 100, 200, 120, "", 0, 0),
        (50, 200, 200, 220, "Valid text", 0, 0)
    ]

    result = pdf.extract_page_blocks(page)

    assert len(result) == 1
    assert result[0]["text"] == "Valid text"


# =========================================================
# TEST 4 - REMOVE REFERENCES AND END MATTER
# =========================================================

def test_remove_non_article_sections_from_blocks():
    pages = [
        {
            "page_number": 1,
            "blocks": [
                {"text": "Introduction"},
                {"text": "Research content"}
            ]
        },
        {
            "page_number": 2,
            "blocks": [
                {"text": "Results"},
                {"text": "More research"}
            ]
        },
        {
            "page_number": 3,
            "blocks": [
                {"text": "References"},
                {"text": "Reference entry"}
            ]
        },
        {
            "page_number": 4,
            "blocks": [
                {"text": "Additional content"}
            ]
        }
    ]

    result = pdf.remove_non_article_sections_from_blocks(pages)

    assert len(result) == 2
    assert "Introduction" in result[0]["text"]
    assert "More research" in result[1]["text"]


def test_remove_non_article_sections_stops_at_funding():
    pages = [
        {
            "page_number": 1,
            "blocks": [{"text": "Research content"}]
        },
        {
            "page_number": 2,
            "blocks": [
                {"text": "Funding"},
                {"text": "Funding details"}
            ]
        },
        {
            "page_number": 3,
            "blocks": [{"text": "More content"}]
        }
    ]

    result = pdf.remove_non_article_sections_from_blocks(pages)

    assert len(result) == 1


def test_remove_non_article_sections_empty_pages():
    result = pdf.remove_non_article_sections_from_blocks([])

    assert result == []


def test_remove_non_article_sections_preserves_page_metadata():
    pages = [
        {
            "page_number": 1,
            "source": "paper.pdf",
            "document_path": "paper.pdf",
            "blocks": [
                {"text": "Research content"}
            ]
        }
    ]

    result = pdf.remove_non_article_sections_from_blocks(pages)

    assert result[0]["page_number"] == 1
    assert result[0]["source"] == "paper.pdf"
    assert result[0]["document_path"] == "paper.pdf"


# =========================================================
# TEST 5 - FIRST PAGE FRONT MATTER
# =========================================================

def test_remove_first_page_front_matter():
    pages = [
        {
            "page_number": 1,
            "blocks": [
                {"text": "DOI: 10.1234/example"},
                {"text": "Keywords: AI, machine learning"},
                {"text": "1 Introduction"},
                {
                    "text": (
                        "This is a substantial research paragraph "
                        "containing more than one hundred and eighty "
                        "characters. It describes the research topic, "
                        "the motivation, the background and the purpose "
                        "of the scientific investigation in detail."
                    )
                },
                {"text": "Author Name"}
            ]
        }
    ]

    result = pdf.remove_first_page_front_matter(pages)

    texts = [block["text"] for block in result[0]["blocks"]]

    assert "DOI: 10.1234/example" not in texts
    assert "Keywords: AI, machine learning" not in texts
    assert "1 Introduction" in texts
    assert any(len(text) >= 180 for text in texts)
    assert "Author Name" not in texts


def test_remove_first_page_front_matter_preserves_other_pages():
    pages = [
        {
            "page_number": 2,
            "blocks": [
                {"text": "Short research paragraph"}
            ]
        }
    ]

    result = pdf.remove_first_page_front_matter(pages)

    assert result == pages


# =========================================================
# TEST 6 - PUBLICATION METADATA REMOVAL
# =========================================================

@pytest.mark.parametrize(
    "line",
    [
        "Received: 10 January 2024",
        "Accepted: 20 February 2024",
        "Published online 2024",
        "e-mail: author@example.com",
        "email: author@example.com",
        "https://doi.org/10.1234/example",
        "Creative Commons Attribution License",
        "Open Access"
    ]
)
def test_remove_publication_metadata(line):
    result = pdf.remove_publication_metadata(
        f"Research content\n{line}\nMore research"
    )

    assert line not in result
    assert "Research content" in result
    assert "More research" in result


def test_remove_publication_metadata_removes_catchword():
    result = pdf.remove_publication_metadata(
        "CATCHWORD Generative AI\nResearch content"
    )

    assert "CATCHWORD" not in result
    assert "Generative AI" in result
    assert "Research content" in result


def test_remove_publication_metadata_empty_text():
    assert pdf.remove_publication_metadata("") == ""


# =========================================================
# TEST 7 - REPEATED HEADER AND FOOTER REMOVAL
# =========================================================

def test_remove_repeated_headers_footers():
    pages = [
        {
            "page_number": 1,
            "text": "Repeated Header\nPage one content"
        },
        {
            "page_number": 2,
            "text": "Repeated Header\nPage two content"
        },
        {
            "page_number": 3,
            "text": "Repeated Header\nPage three content"
        },
        {
            "page_number": 4,
            "text": "Page four content"
        }
    ]

    result = pdf.remove_repeated_headers_footers(pages)

    for page in result:
        assert "Repeated Header" not in page["text"]

    assert "Page one content" in result[0]["text"]


def test_remove_repeated_headers_preserves_unique_lines():
    pages = [
        {"page_number": 1, "text": "Header A\nContent one"},
        {"page_number": 2, "text": "Header B\nContent two"},
        {"page_number": 3, "text": "Header C\nContent three"}
    ]

    result = pdf.remove_repeated_headers_footers(pages)

    assert "Header A" in result[0]["text"]
    assert "Header B" in result[1]["text"]
    assert "Header C" in result[2]["text"]


def test_remove_repeated_headers_empty_pages():
    assert pdf.remove_repeated_headers_footers([]) == []


# =========================================================
# TEST 8 - COMPLETE PDF EXTRACTION
# =========================================================

def test_extract_pdf_rejects_missing_file(tmp_path):
    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        pdf.extract_pdf(missing_file)


def test_extract_pdf_rejects_non_pdf_file(tmp_path):
    text_file = tmp_path / "document.txt"
    text_file.write_text("Sample text", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF"):
        pdf.extract_pdf(text_file)




def test_extract_pdf_success(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    page = document.new_page()

    sample_text = (
        "This is a sample research paragraph for PDF extraction. "
        "It contains enough meaningful content to represent an "
        "actual research article. The paragraph explains the "
        "research background, the purpose of the study, the "
        "methodology, and the expected contribution to the field. "
        "This additional text ensures that the first-page cleaning "
        "logic preserves the article content instead of treating "
        "it as short publication metadata."
    )

    # Insert text inside a rectangle so PyMuPDF wraps it.
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 700),
        sample_text,
        fontsize=10
    )

    document.save(pdf_path)
    document.close()

    result = pdf.extract_pdf(pdf_path)

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["page_number"] == 1
    assert "sample research paragraph" in result[0]["text"]
    assert len(result[0]["text"]) > 180


def test_extract_pdf_closes_document(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    with patch(
        "src.pdf_processor.pymupdf.open"
    ) as mocked_open:

        mocked_document = MagicMock()
        mocked_document.__iter__.return_value = []

        mocked_open.return_value = mocked_document

        pdf.extract_pdf(pdf_path)

        mocked_document.close.assert_called_once()
