# Risk register (opened Week 1, reviewed every week)

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|
| R1 | Duplicate rows inflate accuracy (on all rows, 65.6 % of test rows have an identical twin in training, average of 10 splits: `results/week1_duplicate_leakage.csv`) | High | High | Report all-rows and clean-rows results side by side; Week 5: grouped 5-fold CV measured against the base paper's ordinary folds (docs/07) | Data lead | Open, controlled |
| R2 | Conformal guarantee misread as "always 1 %" | Medium | Medium | State that it holds on average; report the worst single run. Week 5: the guarantee also needs new websites to look like the calibration data; with 1 noisy sign the miss rate rose from 0.71 % to 1.32 % (`results/week5_robustness_summary.csv`) | Model lead | Open, measured |
| R3 | Check B cannot score a live link (needs 30 website signs) | High | Medium | Unknown links shown as CHECK FIRST; live feature collection out of scope | Product lead | Accepted |
| R4 | Trusted list out of date (new supplier missing) → false CHECK FIRST | Medium | Low | Manager edits `config/trusted_list.json`; test that edits work | Product lead | Open |
| R5 | Lookalike rules miss new tricks (homoglyphs, new TLDs) or flag normal words | Medium | High | Week 5: 585 generated lookalikes all caught (was 579), every number-address form caught, ordinary words near a brand no longer PHISHING (was 5 of 13), 1 CHECK FIRST on 110 normal sites (`results/week5_lookalike_summary_*.csv`). No full public suffix list | Security lead | Open, reduced |
| R6 | Package version differences between members change results | Medium | Medium | Pinned `requirements.txt`, fixed seeds, checksum of the dataset | All | Controlled |
| R7 | Sensitive data in logs or in Git | Low | High | No personal fields logged; data, models and logs in `.gitignore` | All | Controlled |
| R8 | Team availability around submissions | Medium | Medium | Weekly meeting, tasks with owners and dates in the minutes | Team leader | Open |
| R9 | Assessor's approval of the final scope still pending | Medium | High | Build on the 27 Nov version; record any change requests in the minutes | Team leader | Open |
| R10 | Noisy or changed website records weaken Check B | Medium | High | Measured in Week 5 (robustness test); Guard still misses about 4 times fewer phishing sites than PhishNet alone; default stays alpha = 1 % | Model lead | Open, measured |
| R11 | Model file replaced or tampered with (a joblib file can run code when loaded) | Low | High | Week 5: SHA-256 saved at training and checked before loading (`src/lepd/integrity.py`) | Security lead | Controlled |
| R12 | Report log edited or deleted to hide a case | Low | Medium | Week 5: hash chain with a check on the Report log tab; manager notes the last hash; 90-day retention | Security lead | Controlled |
| R13 | Some base paper details are unclear (which class is called phishing; over-sampled counts; abstract against Table 5) | Medium | Medium | Week 5: paper rebuilt in its own setting; Naive Bayes label check; our choices stated in docs/07; both label views reported | Model lead | Open, documented |
