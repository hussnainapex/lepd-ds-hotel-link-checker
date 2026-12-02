# Data card: UCI Phishing Websites (id 327)

| Item | Value |
|---|---|
| Source | https://archive.ics.uci.edu/dataset/327/phishing+websites (Mohammad and McCluskey, 2012) |
| File | `Training Dataset.arff`, 800,920 bytes, SHA-256 in `results/data_checksum.txt` |
| Rows / columns | 11,055 / 31 (30 warning signs + `Result`) |
| Values | -1 = phishing sign, 0 = suspicious, 1 = legitimate sign (`Redirect`: 0 / 1) |
| Label | `Result`: -1 = phishing (4,898 rows, 44.3 %), 1 = legitimate (6,157 rows) |
| Missing values | none |
| Duplicates | 5,206 exact duplicate rows; 5,849 unique rows |
| Contradictions | 64 feature patterns appear with both labels (128 unique rows) |
| Clean set | 5,721 rows (unique, no contradictions) |
| Leakage risk | 65.6 % of test rows have an identical twin in training on all rows (10-split average) |
| Personal data | none (each row describes a website, not a person) |
| Licence | CC BY 4.0 (UCI repository) |

Use in this project: all-rows results are reported for comparison with PhishNet 1.0; clean-rows results are
the honest estimate. The model used by the app is trained on clean rows (seed 0).
