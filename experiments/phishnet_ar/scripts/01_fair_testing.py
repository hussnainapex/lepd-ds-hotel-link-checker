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
from src.data import PHI_EASY, PHI_HARD, UCI_EASY, UCI_HARD

rows = []
def add(check, value, note): rows.append({"check": check, "value": value, "note": note}); print(f"{check}: {value}  ({note})")

# 1. UCI duplicates and train/test overlap
raw, _ = arff.loadarff(UCI_FILE)
uci = pd.DataFrame(raw).apply(lambda c: c.str.decode("utf-8").astype(int))
add("UCI rows", len(uci), "UCI Phishing Websites")
add("UCI duplicate rows", int(uci.duplicated().sum()), "rows identical to an earlier row (30 features + label)")
add("UCI rows after removing duplicates", int(len(uci.drop_duplicates())), "P2 contains conflicting labels. The revised tuning study excludes them.")
overlap, exact = [], []
X = uci.drop(columns="Result")
for s in range(10):
    tr, te = train_test_split(X, test_size=0.2, stratify=uci["Result"], random_state=s)
    seen = set(map(tuple, tr.values))
    labelled = set(map(tuple, uci.loc[tr.index].values))
    exact.append(100 * np.mean([tuple(r) in labelled for r in uci.loc[te.index].values]))
    overlap.append(np.mean([tuple(r) in seen for r in te.values]) * 100)
add("UCI feature overlap (%)", round(float(np.mean(overlap)), 1),
    "30 features only, mean of ten original 80/20 splits")
add("UCI feature and label overlap (%)", round(float(np.mean(exact)), 2),
    "30 features and Result, mean of the same ten splits")
dedup = uci.drop_duplicates()
conflicts = dedup.duplicated(subset=list(X.columns), keep=False)
add("UCI conflicting rows removed for P1, P3R and P4", int(conflicts.sum()), "Keep these in P2 for direct comparability")
add("UCI conflict-free rows", int((~conflicts).sum()), "P1 reproduction, P3R tuning and P4 CHECK FIRST")

# 2. Kaggle file used by PhishNet: Index column and label direction
k = pd.read_csv(ROOT / "data" / "kaggle_phishing.csv")
add("Kaggle rows", len(k), "Kaggle comparison copy, includes the row index")
tr, te = train_test_split(k, test_size=0.2, stratify=k["class"], random_state=0)
acc = (DecisionTreeClassifier(random_state=0).fit(tr[["Index"]], tr["class"]).predict(te[["Index"]]) == te["class"]).mean()
add("Accuracy from Index column alone (%)", round(acc * 100, 1),
    f"majority class = {k['class'].value_counts(normalize=True).max()*100:.1f}%. Index is an identifier and is excluded")
add("Kaggle class = 1 rows", int((k["class"] == 1).sum()),
    "Raw label count. Our positive class is phishing.")
add("Correlation of valid HTTPS with class", round(k["HTTPS"].corr(k["class"]), 2),
    "Sanity check consistent with UCI +1 = legitimate. Correlation alone cannot establish class semantics.")

# 3. PhiUSIIL (larger dataset)
phi = pd.read_csv(PHIUSIIL_FILE)
add("PhiUSIIL rows", len(phi), "PhiUSIIL Phishing URL Dataset, donated 2024, URLs mostly from 2023")
feat = phi[PHI_EASY + PHI_HARD]
add("PhiUSIIL duplicate feature rows", int(feat.duplicated().sum()), "removed in our tests")
y = (phi["label"] == 0).astype(int)
acc = cross_val_score(DecisionTreeClassifier(max_depth=2, random_state=0), phi[["URLSimilarityIndex"]], y, cv=3).mean()
add("PhiUSIIL accuracy from URLSimilarityIndex alone (%)", round(acc * 100, 2),
    "every legitimate URL scores 100: a leak; we drop this feature")
Xs, ys, _, _ = load_phiusiil(sample=10000, seed=0)
full = phi.loc[~feat.duplicated()]
add("PhiUSIIL rows used before sampling", len(full), "Deduplicated on the 49 retained numeric features")
if (len(dedup), int((~conflicts).sum()), len(full)) != (5849, 5721, 234651):
    raise ValueError("Row counts differ from the checked data. Investigate before comparing models.")
for name, cols in [("with", list(Xs.columns) + ["URLSimilarityIndex"]), ("without", list(Xs.columns))]:
    Xa = full[cols]; ya = (full["label"] == 0).astype(int).values
    Xa, _, ya, _ = train_test_split(Xa, ya, train_size=10000, stratify=ya, random_state=0)
    a, b, c, d = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=0)
    add(f"PhishNet accuracy on PhiUSIIL {name} URLSimilarityIndex (%)",
        round((phishnet(0).fit(a, c).predict(b) == d).mean() * 100, 2), "10,000-row sample, one 80/20 split")

features = []
def reason(dataset, col, group):
    if dataset == "PhiUSIIL":
        if group == "harder":
            if col in {"DomainLength","IsDomainIP","TLDLength","TLDLegitimateProb","NoOfSubDomain"}:
                return "Host property held fixed in this page-copy experiment."
            return "Address property held fixed even when the page is copied."
        if col == "IsHTTPS":
            return "Certificate use is controllable. This is a borderline assumption."
        if col in {"URLTitleMatchScore", "DomainTitleMatchScore"}:
            return "Title choice affects the score. The address also constrains it."
        return "Page content, structure or behaviour is part of the editable view."
    reasons = {
        "SSLfinal_State": "Certificate availability is controllable. Issuer and age are borderline.",
        "Abnormal_URL": "Registration identity is external. This assignment is varied in sensitivity tests.",
        "Links_pointing_to_page": "Backlinks depend on other sites. Their assignment is tested separately.",
        "Domain_registeration_length": "A registered term entails cost and is held fixed.",
        "age_of_domain": "Registration history predates the observed page.",
        "DNSRecord": "DNS status is kept fixed over a page change.",
        "web_traffic": "External measures depend on visitors.",
        "Page_Rank": "External ranking is outside the current page.",
        "Google_Index": "Search inclusion depends on an external index.",
        "Statistical_report": "Depends on independent reputation records.",
    }
    if col in reasons:
        return reasons[col]
    if col in UCI_EASY[:8]:
        return "Link or host construction is under the site operator's control."
    return "Page or server configuration is under the site operator's control."
for dataset, easy, hard in [("UCI", UCI_EASY, UCI_HARD), ("PhiUSIIL", PHI_EASY, PHI_HARD)]:
    if set(easy) & set(hard) or len(set(easy+hard)) != len(easy+hard):
        raise ValueError("Feature groups must be disjoint and exhaustive.")
    for group, cols in [("easy",easy), ("harder",hard)]:
        features.extend({"dataset":dataset, "feature":c, "group":group, "reason":reason(dataset,c,group)} for c in cols)
pd.DataFrame(features).to_csv(ROOT / "results" / "feature_schema.csv",index=False)
out = ROOT / "results" / "fair_testing.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
