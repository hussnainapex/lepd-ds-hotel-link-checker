# PhishNet-AR: an attack-resistant PhishNet

MIS5320 Capstone Project, Part B (LEPD-DS Hotel Link Checker).

This project rebuilds PhishNet 1.0 (Jain et al., *Scientific Reports* 16:1480, 2026) and makes three changes:

1. **PhishNet-AR (new):** tests PhishNet against phishers who disguise their sites, and builds a model that resists it.
   - The features are split into *easy to fake* (things the phisher controls on their own site) and *hard to fake*.
   - **Stack by trust:** one model sees only the easy-to-fake features, one sees only the hard-to-fake features,
     and a final logistic regression learns how much to trust each. PhishNet instead stacks three algorithms
     that all see the same features.
   - **Attack-aware training:** the training data also contains copies of sites (both classes) with their
     easy-to-fake features copied from real legitimate sites.
2. **Whole-model tuning:** PhishNet tuned one setting (C of the final logistic regression). We tune every model
   in the stack with multi-objective Optuna (NSGA-II), for accuracy and prediction time together.
3. **Fair testing:** duplicates removed, repeated splits, corrected paired t-tests, and data checks.

It uses two datasets: the one PhishNet used (UCI, about 11,000 sites) and a much larger one (PhiUSIIL, about 236,000 URLs).

## Folders

| Path | What it holds |
| --- | --- |
| `data/` | `Training Dataset.arff` (PhishNet dataset (UCI)), `PhiUSIIL_Phishing_URL_Dataset.csv` (2024), `kaggle_phishing.csv` (the Kaggle copy PhishNet used) |
| `src/data.py` | Loads both datasets; lists the easy-to-fake and hard-to-fake features |
| `src/models.py` | `phishnet()` (the rebuild) and `TrustStack` (PhishNet-AR's stack by trust) |
| `src/attacks.py` | The disguise attack and attack-aware training |
| `src/stats.py` | Corrected resampled t-test (Nadeau and Bengio, 2003) |
| `scripts/01_fair_testing.py` | Duplicates, train/test overlap, Index column, label direction, PhiUSIIL leak |
| `scripts/02_attack_test.py` | PhishNet vs attack-aware training vs PhishNet-AR, with and without the disguise |
| `scripts/03_tuning.py` | Multi-objective Optuna tuning and comparison with PhishNet's settings |
| `scripts/04_make_charts.py` | Charts for the report |
| `scripts/05_significance.py` | Significance tests for the attack test |
| `results/` | All CSV results, logs and charts |

## How to run

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
python run_all.py               (about 20-30 minutes)
python scripts/05_significance.py
```

Each script can also be run on its own. `02_attack_test.py` takes optional arguments:
number of UCI splits (default 10), number of PhiUSIIL splits (default 5), PhiUSIIL sample size (default 10,000).

## Data sources

| Dataset | Source | Details |
| --- | --- | --- |
| UCI Phishing Websites | Mohammad, Thabtah and McCluskey; UCI Machine Learning Repository, dataset 327 | 11,055 sites, 30 features coded -1/0/1. SHA-256 `3bcf93b1...7cb3e6` (same file as our Week 1 evidence) |
| Kaggle Phishing Website Detector | Eswar Chand, Kaggle, 2023 | The file PhishNet used: the UCI data minus one row, plus an Index column |
| PhiUSIIL Phishing URL Dataset | Prasad and Chandra; UCI Machine Learning Repository, dataset 967, donated 2024 | 235,795 URLs, mostly from 2023; features from the URL and the page source |

## Limits

- The disguise attack is simulated: easy-to-fake feature values are copied from real legitimate sites. No real phishing sites were built.
- PhiUSIIL runs use a 10,000-row stratified sample per split (5 splits) to keep run time reasonable.
- PhiUSIIL has no outside-reputation features (domain age, traffic). There, "hard to fake" means the URL and domain.
- `results_team_first_run/` holds the team's first run (Linux, Python 3.13, scikit-learn 1.9). `results/` holds the re-run on a
  team Windows PC (Python 3.14, scikit-learn 1.9.1, 8 Dec 2026, log in `results/verify_run_windows.log`). Accuracy and detection
  figures agree within 0.3 points; timings differ because they depend on the machine.
- The datasets are not in Git (see `data/README.md`).
