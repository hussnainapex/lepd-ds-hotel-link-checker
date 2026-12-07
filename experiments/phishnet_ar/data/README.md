# Data for the experiment package (not committed)

Put these files in this folder before running `python run_all.py`:

| File | Source |
| --- | --- |
| `Training Dataset.arff` | UCI Machine Learning Repository, Phishing Websites (dataset 327): https://archive.ics.uci.edu/dataset/327/phishing+websites (same file as `data/raw/` of the main project) |
| `PhiUSIIL_Phishing_URL_Dataset.csv` | UCI Machine Learning Repository, PhiUSIIL Phishing URL Dataset (dataset 967): https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset (about 54 MB) |
| `kaggle_phishing.csv` | Kaggle copy that PhishNet 1.0 used (UCI minus one row plus an Index column); only needed for the Index and label-direction checks in `scripts/01_fair_testing.py` |
