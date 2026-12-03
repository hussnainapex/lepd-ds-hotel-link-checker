# Data acquisition and logging strategy (Week 1)

## Data acquisition

| Step | Evidence |
|---|---|
| Download UCI Phishing Websites (id 327) from the official repository | `data/README.md` (link) |
| Record file size and SHA-256 so every member uses the identical file | `results/data_checksum.txt` |
| Check columns, value range (-1/0/1), missing values, class balance, duplicates, contradicting rows | `scripts/profile_data.py` → `results/week1_data_profile.csv`, `results/week1_feature_values.csv` |

Week 1 findings: 11,055 rows, 31 columns, no missing values; 4,898 phishing and 6,157 legitimate rows;
5,206 exact duplicate rows (only 5,849 unique); 64 feature patterns appear with both labels; 5,721 clean rows.

## What the app logs (Report to IT)

| Field | Example | Purpose |
|---|---|---|
| timestamp_utc | 2026-12-02 10:15:03 | When it was reported |
| staff_role | front desk | Which team sees these attacks (no names) |
| link | https://admin.bookinq.com/extranet | What was received (line breaks removed, max 2,048 characters) |
| verdict | PHISHING | Outcome shown to staff |
| reasons | the reasons shown | Audit of what staff were told |
| risk_level | high caution | Setting in force |
| check_a / check_b | result of each check | Shows which check raised the warning |
| prev_hash / row_hash | 64 hex characters | Week 5 hash chain: an edited, deleted or moved row is detected |

## What is never stored

Passwords, card numbers, guest names, email bodies or the staff member's name. The link may itself contain
tracking tokens; the manager should clear the log after review. Week 5 retention rule: rows older than 90 days
(`report_log_retention_days` in `config/settings.json`) are removed when the Report log tab is opened.

## Security and governance considerations

* The app never opens the reported link, so checking a link cannot infect the PC.
* Logs stay on the hotel PC; they are excluded from Git.
* Week 5 (done): tamper-evidence for the log (hash chain, checked on the Report log tab); the chain has no secret
  key, so the manager notes the last row hash at each review; input length limits in the input box, the log and
  Check A; the caution level is set in `config/settings.json` by the manager and cannot be changed on the staff screen.
