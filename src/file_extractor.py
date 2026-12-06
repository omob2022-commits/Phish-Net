"""Extract inert URL text from CSV, text and PDF inputs."""

import csv
import io
import re
from dataclasses import dataclass

import pymupdf


@dataclass(frozen=True)
class ExtractedURL:
    url: str
    source: str


URL_PATTERN = re.compile(
    r"(?i)\b(?:https?://|www\.|ftp://)?"
    r"(?:localhost|(?:[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?\.)"
    r"+[a-z]{2,63}|(?:\d{1,3}\.){3}\d{1,3})"
    r"(?:[:][0-9]{1,5})?(?:[/?#][^\s<>\"]*)?"
)


def _clean_url(value: str) -> str:
    return value.rstrip(".,;:!?)]")


def extract_urls_from_text(text: str, source: str = "text") -> list[ExtractedURL]:
    """Find URL-like values in text and retain their source label."""
    results = []
    for match in URL_PATTERN.finditer(text or ""):
        url = _clean_url(match.group(0))
        if url:
            results.append(ExtractedURL(url=url, source=source))
    return deduplicate(results)


def deduplicate(results: list[ExtractedURL]) -> list[ExtractedURL]:
    """Preserve source information while removing repeated URL/source pairs."""
    seen = set()
    unique = []
    for result in results:
        key = (result.url, result.source)
        if key not in seen:
            seen.add(key)
            unique.append(result)
    return unique


def extract_urls_from_csv(
    content: bytes,
    url_column: str,
) -> tuple[list[str], list[ExtractedURL]]:
    """Read a CSV, validate its URL column and return columns plus extracted URLs."""
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError("The CSV has no header row.")
    if url_column not in reader.fieldnames:
        raise ValueError(f"Column '{url_column}' was not found in the CSV.")
    results = []
    for line_number, row in enumerate(reader, start=2):
        value = (row.get(url_column) or "").strip()
        if value:
            results.append(ExtractedURL(url=value, source=f"row {line_number}"))
    return reader.fieldnames, deduplicate(results)


def extract_urls_from_pdf(content: bytes) -> list[ExtractedURL]:
    """Extract PDF page text and link annotations, with page traceability."""
    results = []
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.is_encrypted:
            raise ValueError("The PDF is encrypted and cannot be read.")
        for page_number, page in enumerate(document, start=1):
            results.extend(
                extract_urls_from_text(page.get_text("text"), f"page {page_number}")
            )
            for link in page.get_links():
                uri = link.get("uri")
                if uri:
                    results.extend(
                        extract_urls_from_text(uri, f"page {page_number} annotation")
                    )
    return deduplicate(results)
