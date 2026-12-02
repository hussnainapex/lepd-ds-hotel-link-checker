# Risk register (opened Week 1, reviewed every week)

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|
| R1 | Duplicate rows inflate accuracy (on all rows, 65.6 % of test rows have an identical twin in training, average of 10 splits: `results/week1_duplicate_leakage.csv`) | High | High | Report all-rows and clean-rows results side by side | Data lead | Open, controlled |
| R2 | Conformal guarantee misread as "always 1 %" | Medium | Medium | State that it holds on average; report the worst single run | Model lead | Open |
| R3 | Check B cannot score a live link (needs 30 website signs) | High | Medium | Unknown links shown as CHECK FIRST; live feature collection out of scope | Product lead | Accepted |
| R4 | Trusted list out of date (new supplier missing) → false CHECK FIRST | Medium | Low | Manager edits `config/trusted_list.json`; test that edits work | Product lead | Open |
| R5 | Lookalike rules miss new tricks (homoglyphs, new TLDs) | Medium | High | Punycode rule; more test cases planned for Week 6 | Security lead | Open |
| R6 | Package version differences between members change results | Medium | Medium | Pinned `requirements.txt`, fixed seeds, checksum of the dataset | All | Controlled |
| R7 | Sensitive data in logs or in Git | Low | High | No personal fields logged; data, models and logs in `.gitignore` | All | Controlled |
| R8 | Team availability around submissions | Medium | Medium | Weekly meeting, tasks with owners and dates in the minutes | Team leader | Open |
| R9 | Assessor's approval of the final scope still pending | Medium | High | Build on the 27 Nov version; record any change requests in the minutes | Team leader | Open |
