"""Fair-testing checks on the data PhishNet used, and on the newer PhiUSIIL data.
Writes results/fair_testing.csv. Run: python scripts/01_fair_testing.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from src.data import ROOT, UCI_FILE, PHIUSIIL_FILE, load_phiusiil
from src.models import phishnet

rows = []
def add(check, value, note): rows.append({"check": check, "value": value, "note": note}); print(f"{check}: {value}  ({note})")

# 1. UCI duplicates and train/test overlap
raw, _ = arff.loadarff(UCI_FILE)
uci = pd.DataFrame(raw).apply(lambda c: c.str.decode("utf-8").astype(int))
add("UCI rows", len(uci), "UCI Phishing Websites")
add("UCI duplicate rows", int(uci.duplicated().sum()), "rows identical to an earlier row (30 features + label)")
add("UCI rows after removing duplicates", int(len(uci.drop_duplicates())), "'clean rows' used in our tests")
overlap = []
X = uci.drop(columns="Result")
for s in range(10):
    tr, te = train_test_split(X, test_size=0.2, stratify=uci["Result"], random_state=s)
    seen = set(map(tuple, tr.values))
    overlap.append(np.mean([tuple(r) in seen for r in te.values]) * 100)
add("UCI test rows with an exact copy in training (%)", round(float(np.mean(overlap)), 1),
    "80/20 split as in PhishNet, mean of 10 splits; these rows test memory, not detection")

# 2. Kaggle file used by PhishNet: Index column and label direction
k = pd.read_csv(ROOT / "data" / "kaggle_phishing.csv")
add("Kaggle rows", len(k), "same as UCI minus its first row")
tr, te = train_test_split(k, test_size=0.2, stratify=k["class"], random_state=0)
acc = (DecisionTreeClassifier(random_state=0).fit(tr[["Index"]], tr["class"]).predict(te[["Index"]]) == te["class"]).mean()
add("Accuracy from Index column alone (%)", round(acc * 100, 1),
    f"majority class = {k['class'].value_counts(normalize=True).max()*100:.1f}%; Index (row number) carries no signal, so it should not be a feature")
add("Kaggle class = 1 rows", int((k["class"] == 1).sum()),
    "PhishNet calls class 1 'phishing' (55.7%)")
add("Correlation of valid HTTPS with class", round(k["HTTPS"].corr(k["class"]), 2),
    "strongly positive, so class 1 = LEGITIMATE (UCI: Result 1 = legitimate). PhishNet's class names are swapped")

# 3. PhiUSIIL (larger dataset)
phi = pd.read_csv(PHIUSIIL_FILE)
add("PhiUSIIL rows", len(phi), "PhiUSIIL Phishing URL Dataset, donated 2024, URLs mostly from 2023")
feat = phi.drop(columns=["URL", "Domain", "TLD", "Title", "label"])
add("PhiUSIIL duplicate feature rows", int(feat.duplicated().sum()), "removed in our tests")
y = (phi["label"] == 0).astype(int)
acc = cross_val_score(DecisionTreeClassifier(max_depth=2), feat[["URLSimilarityIndex"]], y, cv=3).mean()
add("PhiUSIIL accuracy from URLSimilarityIndex alone (%)", round(acc * 100, 2),
    "every legitimate URL scores 100: a leak; we drop this feature")
Xs, ys, _, _ = load_phiusiil(sample=10000, seed=0)
full = pd.read_csv(PHIUSIIL_FILE).loc[lambda d: ~d.drop(columns=["URL","Domain","TLD","Title","label"]).duplicated()]
for name, cols in [("with", list(Xs.columns) + ["URLSimilarityIndex"]), ("without", list(Xs.columns))]:
    Xa = full[cols]; ya = (full["label"] == 0).astype(int).values
    Xa, _, ya, _ = train_test_split(Xa, ya, train_size=10000, stratify=ya, random_state=0)
    a, b, c, d = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=0)
    add(f"PhishNet accuracy on PhiUSIIL {name} URLSimilarityIndex (%)",
        round((phishnet(0).fit(a, c).predict(b) == d).mean() * 100, 2), "10,000-row sample, one 80/20 split")

out = ROOT / "results" / "fair_testing.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
