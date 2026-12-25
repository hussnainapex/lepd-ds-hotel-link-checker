# LEPD-DS Hotel Link Checker

Phishing decision support for non-technical hotel staff (Capstone Part B, Samad group).
A staff member pastes a suspicious link, or checks a website record, and gets **SAFE**, **CHECK FIRST** or
**PHISHING**, up to three plain-English reasons and the safe next step. Risky cases can be sent to a
"Report to IT" log for the manager.

| Part | What it does | Code |
|---|---|---|
| Check A: lookalike link check | Compares the link with the hotel's trusted list (near copies, brand in front of another site, IP address, punycode) | `src/lepd/lookalike.py` |
| Check B: PhishNet-Guard (Weeks 3 to 5) | PhishNet 1.0 stack (Jain et al., 2026) + class-conditional conformal layer: SAFE / CHECK FIRST / PHISHING at risk level α | `src/lepd/guard.py` |
| Check B: LEPD-Guard (from Week 6) | LEPD model (easy/hard sign split, stack by trust, attack-aware training) under the same conformal layer | `src/lepd/lepd_model.py` |
| Command-line check | One link and/or one website record checked from the terminal, with Report to IT | `scripts/check_site.py` |
| Verdict engine | Strongest warning wins; plain-English reasons; ACSC-based safe actions | `src/lepd/verdict.py`, `src/lepd/features.py` |
| Report to IT log | CSV log of reported cases (no personal data fields; links may contain tokens, see docs/04) | `src/lepd/report_log.py` |
| Test harness | Streamlit screen, kept only for testing (no interface or dashboard is part of the assessed output) | `app/streamlit_app.py` |

## Quick start (Windows 10, PowerShell, Python 3.14)

```powershell
git clone https://github.com/hussnainapex/lepd-ds-hotel-link-checker.git
cd lepd-ds-hotel-link-checker
py -3.14 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # only if Activate.ps1 is blocked
.venv\Scripts\Activate.ps1                                   # in cmd.exe: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python scripts/get_data.py          # downloads UCI, PhiUSIIL and the Kaggle copy, checks each SHA-256
python scripts/train_lepd.py        # trains the LEPD model with CHECK FIRST (about 1 minute)
python scripts/check_site.py --link https://admin.bookinq.com/extranet    # Check A: PHISHING
python scripts/check_site.py --record 15                                  # Check B: PHISHING
python scripts/check_site.py --record 15 --disguised                      # Check B: CHECK FIRST
python scripts/check_site.py --link https://admin.bookinq.com/extranet --report   # add the case to the IT log
python scripts/check_site.py --verify-log      # tamper check of the Report to IT log
python scripts/check_site.py --clean-log       # retention rule (90 days, config/settings.json)
```

Earlier weeks, step by step:

```powershell
python scripts/profile_data.py      # Week 1: data checksum and quality profile
python scripts/run_scenarios.py     # Week 3: 8 hotel scenarios through Check A
python scripts/train.py             # Week 3: train PhishNet-Guard, save models/phishnet_guard.joblib
python scripts/evaluate.py          # Week 3: 10 random splits, all rows and clean rows
python -m pytest -q                 # unit tests
streamlit run app/streamlit_app.py  # test harness only
```

## Week 5: base paper comparison, testing and hardening

Project requirement (3 Dec 2026): no interface or dashboard. The project shows its results next to the base paper
(PhishNet 1.0, Jain et al., 2026), the technical strategy used to improve it, and the practical implications.
See `docs/07_base_paper_comparison.md`.

```powershell
python -m pip install -r requirements-dev.txt
python scripts/base_paper_comparison.py     # PhishNet 1.0 rebuilt in the paper's setting, grouped CV, clean rows, path to the Guard
python scripts/base_paper_comparison.py --quick   # one split, nothing saved (about 1 minute, for a live demo)
python scripts/lookalike_eval.py after      # Check A: 585 generated lookalikes, 110 normal sites, 13 near-brand words
python scripts/evaluate.py week5            # Check B over 10 splits after the refinement
python scripts/robustness_test.py           # Check B with 1 to 5 noisy signs per website
python scripts/measure_speed.py week5       # speed, cold start and memory (P7)
python -m pytest --cov=src/lepd --cov=app   # all tests with coverage
python -m bandit -r src app scripts         # static security scan
python -m pip_audit -r requirements.txt     # known vulnerabilities in the pinned packages
```

## Week 6: LEPD model (attack-resistant Check B)

Project requirement (Week 6): the project needs its own contribution beyond PhishNet 1.0. Check B is now the
**LEPD model** (`src/lepd/lepd_model.py`), still under the same CHECK FIRST (conformal) layer:

* the 30 signs are split into 21 easy to fake (the phisher controls them on their own page) and 9 hard to fake;
* **stack by trust**: one PhishNet-style stack sees only the easy signs, one only the hard signs, and a final
  logistic regression learns how much to trust each (out-of-fold, 3 folds);
* **attack-aware training**: disguised copies of training sites (both classes) are added, with the easy signs
  copied from real legitimate sites.

```powershell
python scripts/train_lepd.py                 # train LEPD-Guard, save models/lepd_guard.joblib and its SHA-256
python scripts/lepd_guard_eval.py            # PhishNet-Guard against LEPD-Guard, 5 splits, normal and fully disguised phishing
python scripts/check_site.py --link https://admin.bookinq.com/login
python scripts/check_site.py --record 15 --disguised    # the same phishing site after a page-clone disguise
python scripts/check_site.py --list 10                  # test websites with their true label
python -m pytest --cov=src/lepd              # all tests with coverage
python -m bandit -r src scripts              # static security scan
```

The full experiment package (two datasets, attack test, whole-model tuning, significance tests) is in
`experiments/phishnet_ar/` with its own README; `results/` there holds the verified re-run.

Week 6 results (from the files in `results/` and `experiments/phishnet_ar/results/`):

| Measure | PhishNet | LEPD |
|---|---|---|
| UCI clean rows, accuracy (10 splits) | 94.29% | 91.52% |
| UCI, false alarms | 5.48% | 13.50% |
| UCI, fully disguised phishing caught | 10.86% | 40.18% (p < 0.001) |
| PhiUSIIL, accuracy (5 splits) | 99.88% | 99.13% |
| PhiUSIIL, fully disguised phishing caught | 13.98% | 88.27% (p < 0.001) |
| Disguised phishing shown as SAFE, Guard at alpha 1% (UCI, 5 splits) | 66.26% | 37.36% |

Tests (final run): 86 passed, 94% line coverage of `src/lepd` (`results/tests.xml`); bandit: no issues
(`results/bandit.json`). The main cost is more false alarms on the small UCI dataset and more CHECK FIRST answers.

## Final report: reproduce every table and figure

The final report uses one full run of `run_project.py`. It runs every step in order, checks the data
hashes, reuses a finished step only when its source and outputs still match, and writes
`results/run_manifest.json` with the settings and file hashes. Use Python 3.12 or 3.13 for the full run.

```powershell
python -m pip install -r requirements-full.txt    # exact versions, including optuna, boruta, shap and matplotlib
python run_project.py --mode demo                 # checker, validation tests and input checks only
python run_project.py --mode full --workers 2     # every experiment (several hours; use --workers 1 on low memory)
python run_project.py --help                      # list of steps
```

`colab/LEPD_Validation_v2.ipynb` runs the same pipeline and can run on Google Colab (CPU runtime). The
outputs of the final run are in `results/` and `experiments/phishnet_ar/results/` (report tables in
`report_tables/`, figures in `figures/`). The final run adds a reserved UCI test for tuning (P3R: 4,576
development rows, 1,145 test rows, no shared input vectors), five complete NSGA-II generations, Boruta
on the development rows only, two full-file PhiUSIIL checks and a test on a second UCI source.

Earlier run (Week 7 draft): `cd experiments/phishnet_ar` then `python run_all.py`, and
`colab/LEPD_Full_Run_Colab.ipynb` (see `colab/README.md`).

## Repository layout

```text
app/            Streamlit staff screen
config/         trusted_list.json (edited by the manager), settings.json (risk levels, log path)
data/           README with the download link; raw data is not committed
colab/          LEPD_Validation_v2.ipynb (final run), LEPD_V2_Integrated.ipynb (final run plus exploratory experiments) and LEPD_Full_Run_Colab.ipynb (earlier run)
docs/           requirements and scope, architecture, environment, logging strategy, risk register, data card, base paper comparison, meeting minutes
results/        CSV evidence produced by the scripts (checksums, profiles, scenario and evaluation results)
scripts/        profile_data.py, run_scenarios.py, train.py, evaluate.py, base_paper_comparison.py, lookalike_eval.py, robustness_test.py, measure_speed.py,
                train_lepd.py, lepd_guard_eval.py, check_site.py (Week 6)
experiments/    phishnet_ar/: disguise and unseen attacks, tuning, Boruta, reserved test, full PhiUSIIL and cross-source tests
reference/      the two earlier-run tables used only for comparison
run_project.py  runs the whole pipeline (final report)
src/lepd/       the package
tests/          pytest unit tests
```

## Limits (stated honestly)

* Check B needs the 30 warning signs of a website. In this prototype they come from the UCI test data;
  collecting them from a live link (domain age, page rank, ...) is future work. A link that is not on the
  trusted list and cannot be checked by Check B is shown as CHECK FIRST, never SAFE.
* The α guarantee holds on average over many test sets, not for every single run.
* The rejection option ("check first") is an established technique; the contribution is applying it with a
  per-class statistical guarantee and a hotel-specific link check, in a form non-technical staff can use.

## References

* Jain, A. et al. (2026) 'PhishNet 1.0: optuna-optimized stacking ensemble with Boruta-based feature selection for phishing URL detection', *Scientific Reports*, 16, 1480. https://doi.org/10.1038/s41598-025-31447-7
* Mohammad, R. and McCluskey, L. (2012) *Phishing Websites* [dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
* Vovk, V., Gammerman, A. and Shafer, G. (2005) *Algorithmic learning in a random world*. New York: Springer.
* Microsoft Threat Intelligence (2025) 'Phishing campaign impersonates Booking.com, delivers a suite of credential-stealing malware', Microsoft Security Blog, March 2025.
* Australian Cyber Security Centre, guidance on recognising and reporting phishing, https://www.cyber.gov.au
