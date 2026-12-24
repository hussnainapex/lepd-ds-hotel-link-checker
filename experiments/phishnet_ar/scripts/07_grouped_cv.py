"""Effect of duplicate rows on every model (Week 7 refinement).

UCI, all 11,055 rows, 30 signs. 5-fold cross-validation twice with the same models:
  ordinary folds (as in PhishNet 1.0) and grouped folds, where rows with an identical feature pattern stay in the
  same fold, so no test row has an exact copy in training.
Models: the six single classifiers of the base paper, PhishNet 1.0, and the four LEPD variants.
Writes results/grouped_cv_folds.csv and results/grouped_cv_summary.csv.
Run: python scripts/07_grouped_cv.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from src.data import ROOT, load_uci
from src.models import phishnet, TrustStack
from src.attacks import attack_aware

SEED = 0
X, y, easy, hard = load_uci(dedupe=False)
groups = pd.factorize(X.astype(str).agg("".join, axis=1))[0]


def bal(X, y):
    return RandomOverSampler(random_state=SEED).fit_resample(X, y)


def single(m):
    return lambda X, y: make_pipeline(MinMaxScaler(), m).fit(*bal(X, y))


class Cols:
    def __init__(self, m, cols):
        self.m, self.cols = m, cols

    def predict(self, X):
        return self.m.predict(X[self.cols])


rng = lambda: np.random.default_rng(SEED)   # noqa: E731
MODELS = {
    "Gradient boosting": single(GradientBoostingClassifier(random_state=SEED)),
    "Decision tree": single(DecisionTreeClassifier(random_state=SEED)),
    "K-nearest neighbours": single(KNeighborsClassifier(n_neighbors=5)),
    "Support vector machine": single(SVC(kernel="linear", random_state=SEED)),
    "Logistic regression": single(LogisticRegression(max_iter=5000, random_state=SEED)),
    "Naive Bayes": single(GaussianNB()),
    "PhishNet 1.0": lambda X, y: phishnet(SEED).fit(*bal(X, y)),
    "Hard features only": lambda X, y: Cols(phishnet(SEED).fit(*bal(X[hard], y)), hard),
    "Attack-aware training only": lambda X, y: phishnet(SEED).fit(*bal(*attack_aware(X, y, easy, rng()))),
    "Stack by trust only": lambda X, y: TrustStack(easy, hard, SEED).fit(*bal(X, y)),
    "LEPD model": lambda X, y: TrustStack(easy, hard, SEED).fit(*bal(*attack_aware(X, y, easy, rng()))),
}

rows = []
t0 = time.perf_counter()
for kind, folds in (("ordinary 5-fold", list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))),
                    ("grouped 5-fold", list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups)))):
    for name, fit in MODELS.items():
        for k, (tr, te) in enumerate(folds):
            if kind.startswith("grouped") and set(groups[tr]).intersection(groups[te]):
                raise ValueError("Grouped fold leakage")
            Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
            p = fit(Xtr, y[tr]).predict(Xte)
            rows.append({"cv": kind, "model": name, "fold": k, "accuracy_%": accuracy_score(y[te], p) * 100,
                         "recall_%": recall_score(y[te], p) * 100, "f1_%": f1_score(y[te], p) * 100,
                         "false_alarm_%": ((p == 1) & (y[te] == 0)).sum() / (y[te] == 0).sum() * 100})
        r = pd.DataFrame(rows)
        r = r[(r.cv == kind) & (r.model == name)]
        print(f"{kind:16s} {name:28s} acc {r['accuracy_%'].mean():.2f}  f1 {r['f1_%'].mean():.2f}  "
              f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)

R = pd.DataFrame(rows)
R.round(3).to_csv(ROOT / "results" / "grouped_cv_folds.csv", index=False)
S = R.groupby(["model", "cv"], sort=False)[["accuracy_%", "f1_%", "false_alarm_%"]].agg(["mean", "std"])
S.columns = [f"{a} ({b})" for a, b in S.columns]
S = S.reset_index()
W = S.pivot(index="model", columns="cv", values=["accuracy_% (mean)", "accuracy_% (std)", "f1_% (mean)"])
W.columns = [f"{a} {b}" for a, b in W.columns]
W = W.loc[list(MODELS)].reset_index()
W["accuracy drop (points)"] = W["accuracy_% (mean) ordinary 5-fold"] - W["accuracy_% (mean) grouped 5-fold"]
W.round(2).to_csv(ROOT / "results" / "grouped_cv_summary.csv", index=False)
print(W.round(2).to_string(index=False))
