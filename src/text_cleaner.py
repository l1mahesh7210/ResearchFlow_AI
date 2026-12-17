
import re


def clean_text(text):

    if not isinstance(text, str):
        return ""

    # Normalize common PDF ligatures.
    replacements = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " "
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    # Remove unwanted control characters.
    text = re.sub(r"[^\w\s.,!?;:()\-/%&'\"+]", "", text)

    # Remove excessive punctuation.
    text = re.sub(r"\.{3,}", "...", text)

    return text.strip()
