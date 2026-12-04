# Phish-Net datasets

The source is the [Malicious URLs Dataset on Kaggle](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset). Each CSV has two columns, `url` and `type`. The labels are benign, defacement, malware and phishing.

| Path relative to data/ | Rows | SHA-256 |
| --- | ---: | --- |
| raw/malicious_phish.csv | 651191 | d83ce942075dd63ed4d11560cfdcd9d512caa3d680e292f22cab484e8f074d01 |
| processed/malicious_urls_cleaned_full.csv | 640995 | e2d1115ae4114d24ca17912e55cddc22fb1d387814c227bcd895856d0d4abea6 |
| processed/malicious_urls_balanced_20k.csv | 20000 | 4feb2f138cd1323f497351a886fdfcf0ee5dd6f2f1a3366387d315825ce3190e |

Use the balanced sample for the initial experiments. It contains 5000 URLs per class, sampled with seed 42. The full cleaned file retains the source class imbalance. The preparation audit reports trimming surrounding whitespace, excluding control characters, percent-encoding internal whitespace, excluding conflicting labels and removing duplicate URLs. Labels represent the source annotations.

The working sample can travel with the repository. Keep the original and full cleaned files locally by default. For full-data work, transfer the full cleaned CSV to the path above and verify its SHA-256. Keep URLs as inert text.
