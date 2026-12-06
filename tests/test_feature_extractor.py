import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

# VS Code can launch this file by path, with only tests/ on the import path.
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_extractor import (
    FEATURE_COLUMNS, extract_features, extract_hostname, extract_path, extract_query,
    export_feature_csv, hostname_length, path_length, query_length, without_web_prefix,
)


class WebPrefixTests(unittest.TestCase):
    def test_equivalent_web_prefixes(self):
        address = "shop.example/Cart?id=42"
        for prefix in ("", "//", "http://", "https://", "HTTPS://"):
            with self.subTest(prefix=prefix):
                self.assertEqual(without_web_prefix(prefix + address), address)

    def test_preserves_embedded_scheme(self):
        address = "shop.example/?next=https://other.example/"
        self.assertEqual(without_web_prefix(address), address)


class HostnameTests(unittest.TestCase):
    def test_nonweb_uris_and_invalid_host_characters(self):
        for url in ("mailto:user@example.test", "bad\\host/path", "bad%5Chost/path", "bad%00host"):
            with self.subTest(url=url):
                self.assertIsNone(extract_hostname(url))
                self.assertIsNone(extract_features(url)["hostname_length"])
        self.assertEqual(extract_hostname("https://mailto:pass@shop.example"), "shop.example")
        self.assertEqual(extract_hostname("shop.example:8443/cart"), "shop.example")

    def test_web_prefixes_and_bare_address(self):
        for prefix in ("", "//", "https://", "HTTP://"):
            with self.subTest(prefix=prefix):
                self.assertEqual(extract_hostname(prefix + "Shop.Example/cart?id=42"), "shop.example")

    def test_host_is_separate_from_credentials_port_and_query(self):
        url = "https://user@shop.example:8443/?next=https://other.example"
        self.assertEqual(extract_hostname(url), "shop.example")
        self.assertEqual(extract_hostname("[2001:db8::1]:8080/cart"), "2001:db8::1")

    def test_unusable_addresses(self):
        for url in ("", "/cart", "https://", "http://[broken", "two words/cart", "ftp://host/file"):
            with self.subTest(url=url):
                self.assertIsNone(extract_hostname(url))


class HostnameLengthTests(unittest.TestCase):
    def test_counts_only_the_hostname(self):
        for url in ("shop.example", "https://shop.example:8443/cart?id=42#total"):
            with self.subTest(url=url):
                self.assertEqual(hostname_length(url), 12)

    def test_counts_subdomains_and_punctuation(self):
        self.assertEqual(hostname_length("my-shop.example"), 15)
        self.assertEqual(hostname_length("a.shop.example"), 14)

    def test_missing_host_has_missing_length(self):
        self.assertIsNone(hostname_length("/cart?id=42"))


class PathTests(unittest.TestCase):
    def test_path_preserves_case_and_encoding_and_excludes_query_and_fragment(self):
        for prefix in ("https://", "//", ""):
            with self.subTest(prefix=prefix):
                address = prefix + "shop.example/Cart/a%2Fb?id=42#total"
                self.assertEqual(extract_path(address), "/Cart/a%2Fb")

    def test_omitted_path_and_explicit_root(self):
        self.assertEqual(extract_path("shop.example?id=42"), "")
        self.assertEqual(extract_path("shop.example/"), "/")

    def test_unusable_address(self):
        for address in ("", "/cart", "https://[broken"):
            with self.subTest(address=address):
                self.assertIsNone(extract_path(address))


class PathLengthTests(unittest.TestCase):
    def test_counts_only_the_encoded_path(self):
        self.assertEqual(path_length("https://shop.example/cart?id=42#total"), 5)
        self.assertEqual(path_length("shop.example/a%2Fb/"), 7)

    def test_empty_path_root_and_missing_host(self):
        self.assertEqual(path_length("shop.example"), 0)
        self.assertEqual(path_length("shop.example/"), 1)
        self.assertIsNone(path_length("/cart"))


class QueryTests(unittest.TestCase):
    def test_preserves_encoded_values_and_repeated_keys(self):
        query = "id=42&id=7&q=a%26b"
        for prefix in ("https://", "//", ""):
            with self.subTest(prefix=prefix):
                self.assertEqual(extract_query(prefix + "shop.example/cart?" + query + "#total"), query)

    def test_empty_or_absent_query(self):
        for suffix in ("/cart", "/cart?", "/cart#total?id=42"):
            with self.subTest(suffix=suffix):
                self.assertEqual(extract_query("shop.example" + suffix), "")

    def test_missing_host(self):
        self.assertIsNone(extract_query("/cart?id=42"))


class QueryLengthTests(unittest.TestCase):
    def test_counts_encoded_query_only(self):
        self.assertEqual(query_length("shop.example/cart?id=42#total"), 5)
        self.assertEqual(query_length("https://shop.example/?a=%26&a=2"), 9)

    def test_empty_query_and_missing_host(self):
        self.assertEqual(query_length("shop.example/cart"), 0)
        self.assertEqual(query_length("shop.example/cart?"), 0)
        self.assertIsNone(query_length("/cart?id=42"))


class FeatureRowTests(unittest.TestCase):
    def test_whole_row_and_column_order(self):
        row = extract_features("https://shop.example/cart?id=42")
        expected = {
            "url_length": 23, "hostname_length": 12, "path_length": 5, "query_length": 5,
            "digit_count": 2, "digit_ratio": 2 / 23, "dot_count": 1, "hyphen_count": 0,
            "slash_count": 1, "at_count": 0, "question_mark_count": 1, "equals_count": 1,
            "percent_count": 0, "path_depth": 1, "hostname_label_count": 2,
            "host_is_ip": 0, "host_has_punycode": 0, "has_nonstandard_port": 0,
        }
        self.assertEqual(row, expected)
        self.assertEqual(tuple(row), tuple(expected))
        self.assertEqual(tuple(row), FEATURE_COLUMNS)
        self.assertEqual(row, extract_features("//shop.example/cart?id=42"))

    def test_structural_flags(self):
        row = extract_features("user@[2001:db8::1]:8443/a//b/")
        self.assertEqual((row["at_count"], row["host_is_ip"], row["hostname_label_count"],
                          row["has_nonstandard_port"], row["path_depth"]), (1, 1, 0, 1, 2))
        row = extract_features("xn--bcher-kva.example:443/a%20b")
        self.assertEqual((row["hyphen_count"], row["percent_count"], row["host_has_punycode"],
                          row["has_nonstandard_port"]), (3, 1, 1, 0))

    def test_missing_values_and_bad_port(self):
        for url in ("", "   ", "x/a\tb"):
            self.assertTrue(all(value is None for value in extract_features(url).values()))
        row = extract_features("example:99999/a")
        self.assertIsNone(row["hostname_length"])
        self.assertGreater(row["url_length"], 0)

    def test_short_long_and_unicode_addresses(self):
        self.assertEqual(extract_features("x")["url_length"], 1)
        self.assertEqual(extract_features("x/" + "a" * 10000)["path_length"], 10001)
        row = extract_features(" café.example/a b ")
        self.assertEqual(row, extract_features("café.example/a%20b"))
        self.assertEqual(row["hostname_length"], 12)


class FeatureExportTests(unittest.TestCase):
    def test_export_preserves_rows_labels_and_direct_features(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.csv"
            output = Path(directory) / "features.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["url", "type"])
                writer.writerow(["https://example.test/a?id=42", "benign"])
                writer.writerow(["shop.example/path", "phishing"])

            self.assertEqual(export_feature_csv(source, output), 2)
            with output.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)

            self.assertEqual(reader.fieldnames, ["url", *FEATURE_COLUMNS, "type"])
            self.assertEqual([row["url"] for row in rows], [
                "https://example.test/a?id=42",
                "shop.example/path",
            ])
            for row in rows:
                direct = extract_features(row["url"])
                for column in FEATURE_COLUMNS:
                    actual = float(row[column]) if direct[column] is not None else None
                    self.assertEqual(actual, direct[column])


if __name__ == "__main__":
    unittest.main(verbosity=2)
