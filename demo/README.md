# Colab demo of the LEPD model

`LEPD_PhishNet_AR_Colab.ipynb` runs the main LEPD experiment in one notebook on Google Colab, so it can be shown
live without setting up the repository. It uses the same datasets, sign groups, disguise attack and settings as
`experiments/phishnet_ar` (10 UCI splits, 5 PhiUSIIL splits of 10,000 rows) and gives the same disguise-attack
result: PhishNet 1.0 catches 10.86% of fully disguised phishing on UCI and 13.98% on PhiUSIIL, the LEPD model
40.2% and 88.27%.

The notebook is written as one file, so it does not import the repository code. Two steps are shorter than in the
repository and their numbers differ a little:

* Tuning: 30 trials on one split here; `experiments/phishnet_ar/scripts/03_tuning.py` runs 40 trials and checks the
  chosen settings on 10 splits.
* CHECK FIRST: a short version of the layer here; `scripts/lepd_guard_eval.py` and `scripts/check_first_workload.py`
  use the project's own split and guard code.

The extended Week 7 tests (same false-alarm level, greedy attack, grouped CV, split sensitivity, SHAP), the hotel
link checker itself and the 81 tests are in the rest of the repository.

## How to run

1. Open colab.research.google.com and upload the notebook.
2. Upload `Training Dataset.arff` and `PhiUSIIL_Phishing_URL_Dataset.csv` to the Files panel (download links are in
   `experiments/phishnet_ar/data/README.md`; the notebook downloads them from UCI if they are missing).
3. Keep `QUICK = False` in the Settings cell for the full run, then Runtime > Run all (about 50 minutes).
