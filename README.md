# LEPD-DS Hotel Link Checker

Phishing decision support for non-technical hotel staff (Capstone Part B, Samad group).
A staff member pastes a suspicious link, or checks a website record, and gets **SAFE**, **CHECK FIRST** or
**PHISHING**, up to three plain-English reasons and the safe next step. Risky cases can be sent to a
"Report to IT" log for the manager.

| Part | What it does | Code |
|---|---|---|
| Check A: lookalike link check | Compares the link with the hotel's trusted list (near copies, brand in front of another site, IP address, punycode) | `src/lepd/lookalike.py` |
| Check B: PhishNet-Guard | PhishNet 1.0 stack (Jain et al., 2026) + class-conditional conformal layer: SAFE / CHECK FIRST / PHISHING at risk level α | `src/lepd/guard.py` |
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
# put "Training Dataset.arff" in data/raw (see data/README.md), then:
python scripts/profile_data.py      # Week 1: data checksum and quality profile
python scripts/run_scenarios.py     # Week 3: 8 hotel scenarios through Check A
python scripts/train.py             # Week 3: train PhishNet-Guard, save models/phishnet_guard.joblib
python scripts/evaluate.py          # Week 3: 10 random splits, all rows and clean rows
python -m pytest -q                 # unit tests
streamlit run app/streamlit_app.py  # test harness only
```

## Week 5: base paper comparison, testing and hardening

Supervisor direction (3 Dec 2026): no interface or dashboard. The project shows its results next to the base paper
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

## Repository layout

```text
app/            Streamlit staff screen
config/         trusted_list.json (edited by the manager), settings.json (risk levels, log path)
data/           README with the download link; raw data is not committed
docs/           requirements and scope, architecture, environment, logging strategy, risk register, data card, base paper comparison, meeting minutes
results/        CSV evidence produced by the scripts (checksums, profiles, scenario and evaluation results)
scripts/        profile_data.py, run_scenarios.py, train.py, evaluate.py, base_paper_comparison.py, lookalike_eval.py, robustness_test.py, measure_speed.py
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
