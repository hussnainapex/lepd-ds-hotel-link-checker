"""Base paper comparison: PhishNet 1.0 (Jain et al., 2026, Scientific Reports 16:1480) rebuilt in its own setting,
then tested honestly, then compared with PhishNet-Guard.

Run from the repository root:  python scripts/base_paper_comparison.py      (about 10 minutes on a laptop)
Live demo version (one split, nothing saved, about 1 minute):  python scripts/base_paper_comparison.py --quick

Stage 1  Paper setting: all 11,055 rows, stratified 80:20 split, Min-Max scaling, random over-sampling of the
         training part, the 24 named Boruta features of the paper's Table 2 (its 25th "feature" is a row Index, which
         carries no phishing meaning and does not exist in the UCI file). Six base classifiers, soft voting and stacking
         (GB + KNN + DT, Logistic Regression meta-learner), with the paper's final Optuna parameters
         (C = 0.0337, penalty l2, solver saga). 10 random splits.
Stage 2  Same pipeline, 5-fold cross-validation on all rows twice: ordinary folds (as in the paper) and grouped folds
         that keep identical feature patterns in the same fold, so a test row never has a copy in training.
Stage 3  Same pipeline on the 5,721 clean rows (duplicates and contradictions removed). 10 random splits.
Stage 4  Our improvement, read from results/week5_guard_10splits.csv (same seeds, same 20% test part).
Also: the paper keeps a row 'Index' as a feature; index_check() tests whether a row number alone predicts the label.

Positive class = phishing (UCI Result = -1). The paper calls its 55.7% majority class "phishing"; in the UCI file the
majority class (6,157 rows) is legitimate, so the script also reports the final model with "legitimate" as positive."""
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from imblearn.over_sampling import RandomOverSampler  # noqa: E402
from imblearn.pipeline import make_pipeline  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier, VotingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.features import FEATURES, LABEL  # noqa: E402

# Paper Table 2 lists 24 named signs + "Index". The six signs Boruta rejected are the other six UCI signs.
REJECTED = ["having_At_Symbol", "port", "Submitting_to_email", "Redirect", "RightClick", "Iframe"]
PAPER_FEATURES = [f for f in FEATURES if f not in REJECTED]

# Numbers reported in the paper (Tables 3, 4, 5 and 7, and the 5-fold CV sentence on page 16).
PAPER = {
    "Gradient boosting": (95.34, 96.02, 95.63, 95.82),
    "Decision tree": (94.98, 95.84, 95.14, 95.49),
    "K-nearest neighbours": (93.85, 95.00, 93.93, 94.46),
    "Support vector machine": (93.08, 93.14, 94.57, 93.85),
    "Logistic regression": (93.03, 93.48, 94.09, 93.79),
    "Naive Bayes": (59.61, 99.42, 27.85, 43.52),
    "Soft voting (GB+KNN+DT)": (95.93, 96.51, 96.19, 96.35),
    "Stacking + LR": (96.07, 96.67, 96.28, 96.47),
    "PhishNet 1.0 (Optuna stacking)": (96.15, 96.83, 96.50, 96.66),
}
PAPER_CV = 96.74
PN = "PhishNet 1.0 (Optuna stacking)"


def models(seed):
    gb = lambda: GradientBoostingClassifier(random_state=seed)            # noqa: E731
    knn = lambda: KNeighborsClassifier(n_neighbors=5)                      # noqa: E731
    dt = lambda: DecisionTreeClassifier(random_state=seed)                 # noqa: E731
    base3 = lambda: [("gb", gb()), ("knn", knn()), ("dt", dt())]           # noqa: E731
    return {
        "Gradient boosting": gb(),
        "Decision tree": dt(),
        "K-nearest neighbours": knn(),
        "Support vector machine": SVC(kernel="linear", random_state=seed),
        "Logistic regression": LogisticRegression(max_iter=5000, random_state=seed),
        "Naive Bayes": GaussianNB(),
        "Soft voting (GB+KNN+DT)": VotingClassifier(base3(), voting="soft"),
        "Stacking + LR": StackingClassifier(base3(), final_estimator=LogisticRegression(max_iter=5000, random_state=seed), cv=5),
        "PhishNet 1.0 (Optuna stacking)": phishnet_paper(seed, only_stack=True),
    }


def phishnet_paper(seed, only_stack=False):
    stack = StackingClassifier(
        [("gb", GradientBoostingClassifier(random_state=seed)), ("knn", KNeighborsClassifier(n_neighbors=5)),
         ("dt", DecisionTreeClassifier(random_state=seed))],
        final_estimator=LogisticRegression(C=0.0337, penalty="l2", solver="saga", max_iter=5000, random_state=seed), cv=5)
    return stack if only_stack else pipe(stack, seed)


def pipe(model, seed):
    """Paper order: Min-Max scaling fitted on training data, then over-sampling of the training data, then the model."""
    return make_pipeline(MinMaxScaler(), RandomOverSampler(random_state=seed), model)


def scores(y, p):
    return {"accuracy_%": accuracy_score(y, p) * 100, "precision_%": precision_score(y, p) * 100,
            "recall_%": recall_score(y, p) * 100, "f1_%": f1_score(y, p) * 100,
            "missed_phishing_%": (1 - recall_score(y, p)) * 100}


def xy(df):
    return df[PAPER_FEATURES], (df[LABEL] == -1).astype(int).values


def split_runs(df, name, seeds=range(10)):
    X, y = xy(df)
    out = []
    for seed in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        for mname, m in models(seed).items():
            t = time.perf_counter()
            p = pipe(m, seed).fit(X_tr, y_tr).predict(X_te)
            row = {"data": name, "seed": seed, "model": mname, **scores(y_te, p), "seconds": time.perf_counter() - t}
            if mname.startswith("PhishNet") or mname == "Naive Bayes":   # the paper's label naming: legitimate as positive
                row.update({f"{k} (legitimate as positive)": v for k, v in scores(1 - y_te, 1 - p).items()
                            if k != "missed_phishing_%"})
            out.append(row)
        print(f"{name:10s} seed {seed}: PhishNet accuracy {out[-1]['accuracy_%']:.2f}%, missed phishing {out[-1]['missed_phishing_%']:.2f}%",
              flush=True)
    return out


def cv_runs(df):
    """5-fold CV of PhishNet 1.0 on all rows: ordinary folds vs folds grouped by identical feature pattern."""
    X, y = xy(df)
    groups = pd.factorize(df[FEATURES].astype(str).agg("".join, axis=1))[0]
    rows = []
    for kind, folds in (("ordinary 5-fold (as in the paper)", StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)),
                        ("grouped 5-fold (no copy of a test row in training)",
                         StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups))):
        for k, (tr, te) in enumerate(folds):
            p = phishnet_paper(0).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            rows.append({"cv": kind, "fold": k, **scores(y[te], p)})
        print(kind, "done", flush=True)
    return rows


def index_check(df):
    """The paper keeps a row 'Index' as a feature. Does the row number alone predict the label in the UCI order?
    Decision tree (depth 8) on the row number only, 10 stratified 80:20 splits, against always guessing the larger class."""
    from sklearn.dummy import DummyClassifier
    X = np.arange(len(df)).reshape(-1, 1)
    y = (df[LABEL] == -1).astype(int).values
    acc, base = [], []
    for seed in range(10):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        acc.append(accuracy_score(y_te, DecisionTreeClassifier(max_depth=8, random_state=seed).fit(X_tr, y_tr).predict(X_te)))
        base.append(accuracy_score(y_te, DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_te)))
    out = pd.DataFrame([{"check": "row number only (UCI order), decision tree depth 8, 10 splits",
                         "accuracy_%": np.mean(acc) * 100, "majority_class_%": np.mean(base) * 100}]).round(2)
    out.to_csv(ROOT / "results" / "week5_base_paper_index_check.csv", index=False)
    print(out.to_string(index=False))


def quick():
    """One split only, nothing saved: the base paper model, the same model on clean rows, then PhishNet-Guard (about 1 minute)."""
    from lepd.guard import evaluate, fit_guard, split
    raw = load()
    cln = clean(raw)
    print("PhishNet 1.0 as published: accuracy 96.15%, recall 96.50% (Table 5)")
    for name, df in (("all rows (paper setting)", raw), ("clean rows (honest test)", cln)):
        X, y = xy(df)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
        s = scores(y_te, phishnet_paper(0).fit(X_tr, y_tr).predict(X_te))
        print(f"Rebuilt PhishNet 1.0, {name}: accuracy {s['accuracy_%']:.2f}%, missed phishing {s['missed_phishing_%']:.2f}%")
    g = evaluate(fit_guard(*split(cln, 0)[:4], seed=0), *split(cln, 0)[4:])
    print(f"PhishNet-Guard alpha 1%, clean rows: missed phishing {g['a0.01_missed_rate_%']:.2f}%, "
          f"CHECK FIRST {g['a0.01_check_first_%']:.1f}%, correct on decided {g['a0.01_accuracy_on_decided_%']:.2f}%")


if __name__ == "__main__" and "--quick" in sys.argv:
    quick()
elif __name__ == "__main__" and "--index-only" in sys.argv:
    index_check(load())
elif __name__ == "__main__":
    t0 = time.perf_counter()
    raw = load()
    cln = clean(raw)
    index_check(raw)
    R = pd.DataFrame(split_runs(raw, "all rows") + split_runs(cln, "clean rows"))
    R.round(3).to_csv(ROOT / "results" / "week5_base_paper_runs.csv", index=False)

    C = pd.DataFrame(cv_runs(raw))
    C.round(3).to_csv(ROOT / "results" / "week5_base_paper_cv_folds.csv", index=False)
    cv = C.groupby("cv", sort=False)[["accuracy_%", "missed_phishing_%"]].agg(["mean", "std"]).round(2)
    cv.columns = [f"{a} ({b})" for a, b in cv.columns]
    cv.loc["paper reported (5-fold CV)", "accuracy_% (mean)"] = PAPER_CV
    cv.to_csv(ROOT / "results" / "week5_base_paper_cv_summary.csv")

    rows = []
    for mname, (a, pr, rc, f1) in PAPER.items():
        r = {"model": mname, "paper_accuracy_%": a, "paper_precision_%": pr, "paper_recall_%": rc, "paper_f1_%": f1}
        for data in ("all rows", "clean rows"):
            s = R[(R.model == mname) & (R.data == data)]
            tag = "ours_all" if data == "all rows" else "ours_clean"
            for k in ("accuracy_%", "precision_%", "recall_%", "f1_%", "missed_phishing_%"):
                r[f"{tag}_{k}"] = s[k].mean()
            r[f"{tag}_accuracy_sd"] = s["accuracy_%"].std()
        rows.append(r)
    S = pd.DataFrame(rows).round(2)
    S.to_csv(ROOT / "results" / "week5_base_paper_summary.csv", index=False)

    # Which class did the paper treat as positive? Compare its Naive Bayes and final-model figures with ours both ways.
    lab = []
    for m in ("Naive Bayes", PN):
        pa = PAPER[m]
        lab.append({"model": m, "view": "paper reported", "precision_%": pa[1], "recall_%": pa[2], "f1_%": pa[3]})
        s = R[(R.model == m) & (R.data == "all rows")]
        lab.append({"model": m, "view": "ours, all rows, phishing as positive",
                    **{k: s[k].mean() for k in ("precision_%", "recall_%", "f1_%")}})
        lab.append({"model": m, "view": "ours, all rows, legitimate as positive",
                    **{k: s[f"{k} (legitimate as positive)"].mean() for k in ("precision_%", "recall_%", "f1_%")}})
    lab = pd.DataFrame(lab).round(2)
    lab.to_csv(ROOT / "results" / "week5_base_paper_label_check.csv", index=False)

    g = pd.read_csv(ROOT / "results" / "week5_guard_10splits.csv")
    g = g[g.data == "clean rows"]
    steps = pd.DataFrame([
        ["1 Paper setting (all rows, 80:20)", "PhishNet 1.0 rebuilt", S.iloc[-1]["ours_all_accuracy_%"], S.iloc[-1]["ours_all_missed_phishing_%"], 0.0],
        ["2 Honest test (clean rows, 80:20)", "PhishNet 1.0 rebuilt", S.iloc[-1]["ours_clean_accuracy_%"], S.iloc[-1]["ours_clean_missed_phishing_%"], 0.0],
        ["3 Our refined PhishNet (clean rows, 60% fit)", "over-sampling inside folds", g["phishnet_accuracy_%"].mean(), g["phishnet_missed_rate_%"].mean(), 0.0],
        ["4 PhishNet-Guard, alpha 5%", "conformal layer", g["a0.05_accuracy_on_decided_%"].mean(), g["a0.05_missed_rate_%"].mean(), g["a0.05_check_first_%"].mean()],
        ["5 PhishNet-Guard, alpha 2%", "conformal layer", g["a0.02_accuracy_on_decided_%"].mean(), g["a0.02_missed_rate_%"].mean(), g["a0.02_check_first_%"].mean()],
        ["6 PhishNet-Guard, alpha 1%", "conformal layer", g["a0.01_accuracy_on_decided_%"].mean(), g["a0.01_missed_rate_%"].mean(), g["a0.01_check_first_%"].mean()],
    ], columns=["stage", "method", "accuracy_% (on decided rows for the Guard)", "missed_phishing_%", "sent_to_check_first_%"]).round(2)
    steps.to_csv(ROOT / "results" / "week5_base_paper_to_guard.csv", index=False)

    pd.set_option("display.width", 220)
    print(S.to_string(index=False)); print(cv.to_string()); print(lab.to_string(index=False)); print(steps.to_string(index=False))
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")
