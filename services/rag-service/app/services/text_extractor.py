from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md"}


class TextExtractionError(Exception):
    pass


def extract_text(filename: str, content: bytes) -> str:
    if Path(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise TextExtractionError("Only .txt and .md files are supported.")

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TextExtractionError("File must be valid UTF-8 text.") from exc

    cleaned = text.strip()
    if not cleaned:
        raise TextExtractionError("Uploaded file is empty.")
    return cleaned
