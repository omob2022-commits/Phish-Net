"""Extract features from URL text without contacting the host."""

import argparse
import csv
import argparse
import csv
import re
from ipaddress import ip_address
from pathlib import Path
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import SplitResult, quote, unquote, urlsplit

from src.data_prep import CLASSES, COLUMNS, CONTROL, SPACE


_COUNT_SYMBOLS = (
    ("dot_count", "."), ("hyphen_count", "-"), ("slash_count", "/"),
    ("at_count", "@"), ("question_mark_count", "?"), ("equals_count", "="),
    ("percent_count", "%"),
)
FEATURE_COLUMNS = (
    "url_length", "hostname_length", "path_length", "query_length", "digit_count",
    "digit_ratio", *(name for name, symbol in _COUNT_SYMBOLS), "path_depth",
    "hostname_label_count", "host_is_ip", "host_has_punycode", "has_nonstandard_port",
)


def without_web_prefix(url: str) -> str:
    """Return URL text without a leading HTTP(S) scheme or network-path prefix."""
    return re.sub(r"^(?:https?:)?//", "", url, count=1, flags=re.IGNORECASE)


def _address_text(url: str) -> str:
    """Prepare the same encoded text for lengths, counts and parsing."""
    text = url.strip()
    if CONTROL.search(text):
        return ""
    return without_web_prefix(SPACE.sub(lambda match: quote(match[0], safe=""), text))


def _split_address_text(address: str, original: str) -> SplitResult | None:
    if re.match(r"^(?:mailto|tel|data|urn|javascript):", original.strip(), flags=re.IGNORECASE):
        return None
    if re.match(r"^[a-z][a-z0-9+.-]*://", address, flags=re.IGNORECASE):
        return None
    try:
        # The leading // makes urlsplit read the first component as an authority.
        parts = urlsplit("//" + address)
        hostname = parts.hostname
        # Accessing port validates its syntax and range.
        _ = parts.port
    except ValueError:
        return None
    if not hostname:
        return None
    decoded_host = unquote(hostname)
    if "\\" in decoded_host or CONTROL.search(decoded_host) or any(char.isspace() for char in decoded_host):
        return None
    return parts


def extract_hostname(url: str) -> str | None:
    """Return the host of a web URL or bare address, or None for a missing host."""
    parts = _split_address_text(_address_text(url), url)
    return parts.hostname if parts else None


def hostname_length(url: str) -> int | None:
    """Count characters in the extracted hostname, including dots and hyphens."""
    hostname = extract_hostname(url)
    return len(hostname) if hostname is not None else None


def extract_path(url: str) -> str | None:
    """Return the encoded path, empty for an omitted path, or None for an unusable address."""
    parts = _split_address_text(_address_text(url), url)
    return parts.path if parts else None


def path_length(url: str) -> int | None:
    """Count characters in the encoded path, including slashes."""
    path = extract_path(url)
    return len(path) if path is not None else None


def extract_query(url: str) -> str | None:
    """Return the encoded query, empty if absent, or None for an unusable address."""
    parts = _split_address_text(_address_text(url), url)
    return parts.query if parts else None


def query_length(url: str) -> int | None:
    """Count characters in the encoded query, excluding its leading delimiter."""
    query = extract_query(url)
    return len(query) if query is not None else None


def extract_features(url: str) -> dict[str, int | float | None]:
    """Build one ordered numeric row from inert URL text for training or prediction."""
    address = _address_text(url)
    row = dict.fromkeys(FEATURE_COLUMNS)
    if not address:
        return row
    digits = sum("0" <= char <= "9" for char in address)
    row.update(url_length=len(address), digit_count=digits, digit_ratio=digits / len(address))
    for name, symbol in _COUNT_SYMBOLS:
        row[name] = address.count(symbol)

    parts = _split_address_text(address, url)
    if parts is None:
        return row
    host = parts.hostname
    try:
        ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
    labels = [label for label in host.split(".") if label]
    row.update(
        hostname_length=len(host), path_length=len(parts.path), query_length=len(parts.query),
        path_depth=sum(bool(segment) for segment in parts.path.split("/")),
        hostname_label_count=0 if is_ip else len(labels), host_is_ip=int(is_ip),
        host_has_punycode=int(any(label.startswith("xn--") for label in labels)),
        has_nonstandard_port=int(parts.port not in (None, 80, 443)),
    )
    return row


def export_feature_csv(source: Path, output: Path) -> int:
    """Export the ordered 18-feature schema alongside source URL and label."""
    with source.open("r", encoding="utf-8-sig", newline="") as source_stream:
        reader = csv.DictReader(source_stream)
        if reader.fieldnames != ["url", "type"]:
            raise ValueError("Expected CSV header url,type")
        source_rows = list(reader)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as output_stream:
        writer = csv.DictWriter(
            output_stream,
            fieldnames=["url", *FEATURE_COLUMNS, "type"],
        )
        writer.writeheader()
        for source_row in source_rows:
            url = source_row["url"]
            writer.writerow(
                {
                    "url": url,
                    **extract_features(url),
                    "type": source_row["type"],
                }
            )
    return len(source_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/malicious_urls_balanced_20k.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/malicious_urls_balanced_20k_features.csv"),
    )
    args = parser.parse_args()
    count = export_feature_csv(args.input, args.output)
    print(f"Exported {count:,} rows to {args.output}")


def export_features(source: Path, output: Path) -> int:
    """Write unscaled features in source order, replacing the output after a complete run."""
    if source.resolve() == output.resolve():
        raise ValueError("Choose an output path different from the source CSV.")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != COLUMNS:
            raise ValueError("Expected a cleaned CSV with header url,type.")
        output.parent.mkdir(parents=True, exist_ok=True)
        # Stage beside the output so Windows inherits the project directory's access rules.
        target = NamedTemporaryFile(mode="w", dir=output.parent, suffix=".tmp",
                                    encoding="utf-8-sig", newline="", delete=False)
        staged = Path(target.name)
        count = 0
        try:
            with target:
                writer = csv.DictWriter(target, fieldnames=("url", *FEATURE_COLUMNS, "type"))
                writer.writeheader()
                for record in reader:
                    if len(record) != 2 or not record[0].strip() or record[1] not in CLASSES:
                        raise ValueError(f"Expected a URL and known label at line {reader.line_num}.")
                    url, label = record
                    writer.writerow({"url": url, **extract_features(url), "type": label})
                    count += 1
            if count == 0:
                raise ValueError("The source CSV contains no data rows.")
            staged.replace(output)
        finally:
            staged.unlink(missing_ok=True)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export URL features from a cleaned, labeled CSV.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/malicious_urls_balanced_20k.csv"))
    parser.add_argument("--output", type=Path, help="Defaults to <input_stem>_features.csv beside the input.")
    args = parser.parse_args()
    destination = args.output or args.input.with_name(args.input.stem + "_features.csv")
    print(f"Exported {export_features(args.input, destination)} rows to {destination}")
