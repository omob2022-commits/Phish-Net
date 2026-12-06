import unittest

import pymupdf

from src.file_extractor import (
    extract_urls_from_csv,
    extract_urls_from_pdf,
    extract_urls_from_text,
)


class FileExtractorTests(unittest.TestCase):
    def test_text_extraction(self):
        results = extract_urls_from_text(
            "Visit https://example.test/a?x=1 and example.org/login.",
            "page 1",
        )
        self.assertEqual([item.url for item in results], [
            "https://example.test/a?x=1",
            "example.org/login",
        ])
        self.assertTrue(all(item.source == "page 1" for item in results))

    def test_text_extraction_preserves_query_without_path(self):
        results = extract_urls_from_text(
            "https://example.org?id=42 and example.net/search?q=phish#results",
        )
        self.assertEqual(
            [item.url for item in results],
            [
                "https://example.org?id=42",
                "example.net/search?q=phish#results",
            ],
        )

    def test_csv_column_selection_and_rows(self):
        content = b"url,notes\nhttps://example.test/login,ok\nexample.org/a,bad\n"
        columns, results = extract_urls_from_csv(content, "url")
        self.assertEqual(columns, ["url", "notes"])
        self.assertEqual([item.source for item in results], ["row 2", "row 3"])
        with self.assertRaises(ValueError):
            extract_urls_from_csv(content, "missing")

    def test_pdf_text_and_annotation_sources(self):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Open https://example.test/report")
        page.insert_link({
            "from": pymupdf.Rect(72, 100, 180, 112),
            "kind": pymupdf.LINK_URI,
            "uri": "https://linked.test/path",
        })
        pdf = document.tobytes()
        document.close()

        results = extract_urls_from_pdf(pdf)
        self.assertEqual(
            [(item.url, item.source) for item in results],
            [
                ("https://example.test/report", "page 1"),
                ("https://linked.test/path", "page 1 annotation"),
            ],
        )

    def test_empty_and_encrypted_pdf(self):
        document = pymupdf.open()
        document.new_page()
        pdf = document.tobytes()
        document.close()
        self.assertEqual(extract_urls_from_pdf(pdf), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
