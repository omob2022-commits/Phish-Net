"""Reproduce the audited URL datasets without contacting the URLs."""

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote



# Sampling order matters because the four draws share a random generator.
CLASSES = ("benign", "defacement", "phishing", "malware")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
SPACE = re.compile(r"\s")
COLUMNS = ["url", "type"]


def clean(source: Path):
    """Return clean rows and an exclusion log with physical CSV line numbers."""
    rows = []
    labels = defaultdict(set)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != COLUMNS:
            raise ValueError("Expected CSV header url,type")
        while True:
            line = reader.line_num + 1
            record = next(reader, None)
            if record is None:
                break
            if len(record) != 2:
                raise ValueError(f"Expected two fields at line {line}")
            original, label = record
            url = original.strip()
            reason = ""
            if label not in CLASSES:
                reason = "unknown_or_missing_label"
            elif not url:
                reason = "empty_url"
            elif CONTROL.search(url):
                reason = "control_character_in_url"
            else:
                url = SPACE.sub(lambda match: quote(match[0], safe=""), url)
                labels[url].add(label)
            rows.append((line, original, url, label, reason))

    kept, audit = [], []
    seen = set()
    for line, original, url, label, reason in rows:
        if not reason:
            if len(labels[url]) > 1:
                reason = "conflicting_labels_for_same_url"
            elif url in seen:
                reason = "duplicate_url_same_label"
        if reason:
            audit.append((line, original, url, label, reason))
        else:
            seen.add(url)
            kept.append((url, label))
    return kept, audit


def balanced_sample(rows, per_class: int, seed: int):
    """Draw without replacement within each class and shuffle the combined rows."""
    if per_class < 1:
        raise ValueError("per-class must be positive")
    groups = defaultdict(list)
    for row in rows:
        groups[row[1]].append(row)
    generator = random.Random(seed)
    sample = []
    for label in CLASSES:
        if len(groups[label]) < per_class:
            raise ValueError(f"Too few rows for {label}: {len(groups[label])}")
        sample.extend(generator.sample(groups[label], per_class))
    generator.shuffle(sample)
    return sample


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def prepare(source: Path, output: Path, per_class: int, seed: int):
    """Publish one complete run into a new directory, preserving reference files."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    rows, audit = clean(source)
    sample = balanced_sample(rows, per_class, seed)
    sample_name = "malicious_urls_balanced_20k.csv" if len(sample) == 20000 else f"malicious_urls_balanced_{len(sample)}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        write_csv(staged / "malicious_urls_cleaned_full.csv", COLUMNS, rows)
        write_csv(staged / sample_name, COLUMNS, sample)
        write_csv(staged / "malicious_urls_excluded_audit.csv",
                  ["source_line", "original_url", "normalized_url", "type", "exclusion_reason"], audit)
        staged.rename(output)
    print(f"Source: {len(rows) + len(audit)}, cleaned: {len(rows)}, sample: {len(sample)}")
    print("Exclusions:", dict(Counter(row[-1] for row in audit)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/malicious_phish.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/reproduced"))
    parser.add_argument("--per-class", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.input, args.output, args.per_class, args.seed)
