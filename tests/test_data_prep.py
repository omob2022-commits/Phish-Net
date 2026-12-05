import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_prep import CLASSES, balanced_sample, clean


class DataPreparationTests(unittest.TestCase):
    def read_rows(self, records):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows(records)
            return clean(path)

    def test_conflicts_duplicates_and_normalization(self):
        kept, audit = self.read_rows([
            ["url", "type"], [" a b ", "benign"], ["a%20b", "benign"],
            ["x", "phishing"], ["x", "malware"], ["a\tb", "benign"],
            ["", "phishing"], ["example", "unknown"],
        ])
        self.assertEqual(kept, [("a%20b", "benign")])
        self.assertEqual([row[-1] for row in audit], [
            "duplicate_url_same_label", "conflicting_labels_for_same_url",
            "conflicting_labels_for_same_url", "control_character_in_url",
            "empty_url", "unknown_or_missing_label",
        ])
        self.assertEqual([row[0] for row in audit], list(range(3, 9)))

    def test_invalid_schema_and_record_width(self):
        for records in ([["type", "url"]], [["url", "type"], ["only-one-field"]]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.read_rows(records)

    def test_balanced_reproducible_sampling(self):
        rows = [(f"{label}-{i}", label) for label in CLASSES for i in range(6)]
        sample = balanced_sample(rows, 3, 42)
        self.assertEqual(sample, balanced_sample(rows, 3, 42))
        self.assertEqual(len(set(sample)), 12)
        for label in CLASSES:
            self.assertEqual(sum(row[1] == label for row in sample), 3)
        with self.assertRaises(ValueError):
            balanced_sample(rows, 7, 42)
