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

## What is never stored

Passwords, card numbers, guest names, email bodies or the staff member's name. The link may itself contain
tracking tokens; the manager should clear the log after review (retention rule to be added in Week 6).

## Security and governance considerations

* The app never opens the reported link, so checking a link cannot infect the PC.
* Logs stay on the hotel PC; they are excluded from Git.
* Week 6 plan: tamper-evidence for the log (hash chain), input length limits enforced everywhere, settings
  editable by the manager only.
