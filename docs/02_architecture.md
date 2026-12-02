# Architecture

```text
 staff pastes a link ──► Check A: lookalike link check (offline, trusted_list.json)
                                │  TRUSTED / PHISHING / CHECK FIRST / NOT ON LIST
                                ▼
 website record (30 signs) ─► Check B: PhishNet stack (GB + KNN + DT → LR)
                                │   + Mondrian conformal layer (calibration set, risk level α)
                                │  SAFE / CHECK FIRST / PHISHING
                                ▼
                         Verdict engine: strongest warning wins
                         + up to 3 plain-English reasons (features.py, link rules)
                         + safe next step (ACSC guidance)
                                ▼
                 Streamlit staff screen ──► "Report to IT" ──► logs/report_log.csv ──► manager
```

## Components

Built in Week 1: `data.py`, `features.py`. Planned in Week 1 and built in Week 3: `lookalike.py`, `guard.py`, `verdict.py`, `report_log.py`, the app.

| Module | Responsibility | Key design decision |
|---|---|---|
| `lookalike.py` | Parse the host, find the registrable domain (a fixed list of two-level endings such as .com.au, .co.uk), compare with the trusted list | Edit distance after homoglyph normalisation (rn→m, 0→o, 1→l ...); text only, no network access |
| `guard.py` | Train PhishNet and calibrate the conformal cut-offs | 60 % fit / 20 % calibration / 20 % test; random over-sampling only on the fit part; (n+1)-corrected quantile |
| `verdict.py` | Combine checks, choose reasons and actions | A pasted link that is unknown and not checked by Check B → CHECK FIRST |
| `features.py` | Plain-English wording of the 30 UCI signs | Staff never see feature names |
| `report_log.py` | Append reported cases to CSV | Stores no passwords, card data or guest names; strips line breaks |
| `app/streamlit_app.py` | Staff screen, settings, log view | Runs locally on a hotel PC; no cloud, no GPU |

## Data flow and split (Check B)

The UCI file (11,055 rows) is cleaned to 5,721 rows (duplicates and contradicting rows removed). Each run
splits it stratified into 60 % fit, 20 % calibration and 20 % test. The calibration rows are never used for
training; they only set the two cut-offs. The app's demo records come from the test part only.
