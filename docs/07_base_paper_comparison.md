# Base paper comparison (Week 5)

Base paper: Jain, A. et al. (2026) 'PhishNet 1.0: optuna-optimized stacking ensemble with Boruta-based feature selection for phishing URL detection', *Scientific Reports*, 16, 1480. https://doi.org/10.1038/s41598-025-31447-7

Supervisor direction (3 Dec 2026): no interface or dashboard; show the results next to the base paper, the exact technical strategy used to improve it, and the practical implications. Everything below is produced by `python scripts/base_paper_comparison.py` (about 10 minutes). A one-split version for a live demo: `python scripts/base_paper_comparison.py --quick`.

## 1. Paper setting rebuilt

All 11,055 UCI rows, stratified 80:20 split (seeds 0 to 9), Min-Max scaling and random over-sampling fitted on the training part only, the 24 named Boruta features of the paper's Table 2 (its 25th column, `Index`, is a row number and is left out). PhishNet 1.0 = stacking of Gradient Boosting, KNN (k = 5) and a Decision Tree with a Logistic Regression meta-learner (C = 0.0337, l2, saga: the paper's final Optuna values). Phishing is the positive class.

| Model | Paper accuracy % | Ours, all rows % (sd) | Paper recall % | Ours, all rows recall % | Ours, clean rows accuracy % | Ours, clean rows: phishing missed % |
|---|---|---|---|---|---|---|
| Gradient boosting | 95.34 | 94.79 (0.45) | 95.63 | 93.80 | 95.11 | 5.77 |
| Decision tree | 94.98 | 96.24 (0.44) | 95.14 | 94.90 | 93.89 | 6.31 |
| K-nearest neighbours | 93.85 | 94.37 (0.40) | 93.93 | 93.79 | 93.27 | 6.24 |
| Support vector machine | 93.08 | 92.71 (0.42) | 94.57 | 90.37 | 93.01 | 8.63 |
| Logistic regression | 93.03 | 92.64 (0.59) | 94.09 | 91.04 | 93.04 | 8.02 |
| Naive Bayes | 59.61 | 60.63 (0.58) | 27.85 | 99.85 | 66.36 | 0.02 |
| Soft voting (GB+KNN+DT) | 95.93 | 96.73 (0.34) | 96.19 | 95.80 | 95.43 | 4.89 |
| Stacking + LR | 96.07 | 96.67 (0.36) | 96.28 | 95.74 | 95.83 | 4.62 |
| PhishNet 1.0 (Optuna stacking) | 96.15 | 96.73 (0.33) | 96.50 | 95.78 | 95.68 | 4.75 |

## 2. Cross-validation: ordinary against grouped folds

| 5-fold CV of PhishNet 1.0, all rows | Accuracy % (mean) | sd | Phishing missed % |
|---|---|---|---|
| ordinary 5-fold (as in the paper) | 96.66 | 0.55 | 4.04 |
| grouped 5-fold (no copy of a test row in training) | 94.72 | 0.96 | 5.53 |
| paper reported (5-fold CV) | 96.74 | - | - |

Grouped folds keep identical feature patterns in one fold, so a test row never has a copy in training.

## 3. From the base paper model to PhishNet-Guard (clean rows unless stated)

| Stage | Correct % (Guard: on decided websites) | Phishing shown as SAFE % | Sent to CHECK FIRST % |
|---|---|---|---|
| Paper setting (all rows, 80:20) | 96.73 | 4.22 | 0.0 |
| Honest test (clean rows, 80:20) | 95.68 | 4.75 | 0.0 |
| Our refined PhishNet (clean rows, 60% fit) | 95.56 | 4.94 | 0.0 |
| PhishNet-Guard, alpha 5% | 96.26 | 4.08 | 1.9 |
| PhishNet-Guard, alpha 2% | 97.93 | 1.64 | 8.1 |
| PhishNet-Guard, alpha 1% | 99.08 | 0.68 | 17.4 |

Stage 3 trains on 60% of the rows because 20% is kept back for calibration (results/week5_guard_10splits.csv).

## 4. Points in the paper we could not match exactly

* **Index column.** Kept by Boruta in the paper. In the UCI order a row number alone gives 55.49% accuracy against 55.68% for always guessing the larger class, so it carries no signal here.
* **Which class is "phishing".** The paper calls its 55.7% class phishing (label 1). In the UCI file the larger class (6,157 rows) is legitimate. Our check:

| Model | View | Precision % | Recall % | F1 % |
|---|---|---|---|---|
| Naive Bayes | paper reported | 99.42 | 27.85 | 43.52 |
| Naive Bayes | ours, all rows, phishing as positive | 52.97 | 99.85 | 69.21 |
| Naive Bayes | ours, all rows, legitimate as positive | 99.59 | 29.41 | 45.40 |
| PhishNet 1.0 (Optuna stacking) | paper reported | 96.83 | 96.50 | 96.66 |
| PhishNet 1.0 (Optuna stacking) | ours, all rows, phishing as positive | 96.81 | 95.78 | 96.29 |
| PhishNet 1.0 (Optuna stacking) | ours, all rows, legitimate as positive | 96.67 | 97.48 | 97.07 |

* **Over-sampled counts.** The paper reports 6,157 + 6,157 training rows after over-sampling; an 80% training part has about 4,926 rows of the larger class. We followed the stated order (split first, over-sample the training part only).
* **Abstract against Table 5.** The two give different precision, recall and F1 for the final model; Table 5 is used.
* **SHAP table.** It names features (for example `url_entropy`, `whois_info_complete`) that are not in this dataset, so explanations are not compared.
