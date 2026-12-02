# Requirements and scope (Week 1 refinement of Part A / Part B proposal)

Version 1.1, Week 1. Source: Part B proposal "LEPD-DS Hotel Link Checker" (27 Nov 2026).

## Aim

Give non-technical hotel staff a clear answer for a suspicious link or website (SAFE, CHECK FIRST or
PHISHING), the reasons in plain English and the safe next step, while keeping phishing wrongly shown as safe
as low as possible.

## Product objectives and acceptance targets

| No. | Requirement | Acceptance target | Week built |
|---|---|---|---|
| P1 | Lookalike link check against the hotel's editable trusted list (near copies, brand in front of another site, brand inside another address, IP addresses) | All 8 written hotel scenarios correct; list editable without code changes | 3 |
| P2 | Three-way verdict SAFE / CHECK FIRST / PHISHING; doubt is never hidden | Phishing shown as SAFE about α or less on test data (α = 1%) | 3 |
| P3 | Risk setting for the manager (α = 5%, 2%, 1%) | Settings show the trade-off from test results | 3 |
| P4 | Up to 3 plain-English reasons per verdict, no technical feature names | All 30 signs and all link rules written as sentences | 3 |
| P5 | Safe next step with every verdict | Actions written from ACSC guidance | 3 |
| P6 | "Report to IT" log of CHECK FIRST and PHISHING cases | Log file the manager can download | 3 (integrity: 6) |
| P7 | Fast and light enough for a hotel PC | Verdict < 1 s, model file < 5 MB, link check works offline | 3 (measured: 6) |
| P8 | Works end to end on hotel situations | Demo: 8 scenarios + test records | 3 / 6 |

## Refinement decisions in Week 1

| Decision | Reason |
|---|---|
| Model comparison and duplicate removal are kept as **data checks**, not as the contribution | Assessor feedback in the 26 Nov class: these are lab work |
| The contribution is the product layer: Check A, the conformal SAFE / CHECK FIRST / PHISHING layer and the staff output | Gives a measurable safety gain (missed phishing) and a usable result for staff |
| An unknown link that only Check A can examine is shown as **CHECK FIRST**, never SAFE | Check B needs 30 website signs that a pasted link alone does not give; showing SAFE would hide doubt (P2) |
| Results are reported on **all rows and on clean rows** | 5,206 of 11,055 rows are exact duplicates; clean rows give an honest estimate |
| No live web fetching in the prototype | Safety (staff never open the page) and scope; live feature collection is future work |

## In scope / out of scope

In scope: link check, PhishNet rebuild with the conformal layer, staff screen, report log, tests on UCI data
and on the written hotel scenarios.

Out of scope: collecting the 30 signs from live websites, email-client plug-ins, adversarial (evasion)
attacks, user study with real staff (needs the assessor's approval and ethics clearance), deep learning.
