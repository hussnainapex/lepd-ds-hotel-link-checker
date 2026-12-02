"""Check B: PhishNet rebuild + PhishNet-Guard conformal layer (objectives P2, P3).

PhishNet 1.0 (Jain et al., 2026) stacks Gradient Boosting, KNN and a Decision Tree with a Logistic Regression
meta-learner. PhishNet-Guard adds class-conditional (Mondrian) split conformal prediction (Vovk, Gammerman and
Shafer, 2005): 20% of all rows (a quarter of the training part) is held out for calibration and sets one cut-off per class, so that on
average at most a share alpha of phishing websites is wrongly shown as SAFE."""
from dataclasses import dataclass

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from .features import FEATURES, LABEL

SAFE, CHECK, PHISHING = "SAFE", "CHECK FIRST", "PHISHING"


def phishnet(seed: int = 0):
    """PhishNet-style stacking model (base learners GB, KNN, DT; meta-learner LR)."""
    stack = StackingClassifier(
        estimators=[("gb", GradientBoostingClassifier(random_state=seed)),
                    ("knn", KNeighborsClassifier(n_neighbors=5)),
                    ("dt", DecisionTreeClassifier(random_state=seed))],
        final_estimator=LogisticRegression(C=0.0337, solver="saga", max_iter=5000),
        cv=5)
    return make_pipeline(MinMaxScaler(), stack)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample (n+1) corrected quantile of non-conformity scores."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    return float(np.sort(scores)[min(max(k, 0), n - 1)])


@dataclass
class Guard:
    model: object
    cal_scores: dict          # class -> non-conformity scores on the calibration set (1 - p(class))
    seed: int = 0

    def cutoffs(self, alpha: float) -> dict:
        return {c: conformal_quantile(self.cal_scores[c], alpha) for c in (0, 1)}

    def predict_sets(self, X, alpha: float):
        """Boolean array (n, 2): column 0 = 'legitimate' is in the prediction set, column 1 = 'phishing' is."""
        p = self.model.predict_proba(X)
        q = self.cutoffs(alpha)
        return np.stack([1 - p[:, c] <= q[c] for c in (0, 1)], axis=1), p[:, 1]

    def verdicts(self, X, alpha: float):
        sets, p_phish = self.predict_sets(X, alpha)
        out = np.where(sets[:, 0] & ~sets[:, 1], SAFE, np.where(sets[:, 1] & ~sets[:, 0], PHISHING, CHECK))
        return out, p_phish


def split(df, seed: int = 0):
    """60% fit / 20% calibration / 20% test, stratified. y = 1 means phishing (Result == -1)."""
    X, y = df[FEATURES], (df[LABEL] == -1).astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=seed)
    return X_fit, y_fit, X_cal, y_cal, X_te, y_te


def fit_guard(X_fit, y_fit, X_cal, y_cal, seed: int = 0) -> Guard:
    Xb, yb = RandomOverSampler(random_state=seed).fit_resample(X_fit, y_fit)
    model = phishnet(seed).fit(Xb, yb)
    p_cal = model.predict_proba(X_cal)
    cal_scores = {c: 1 - p_cal[y_cal == c, c] for c in (0, 1)}
    return Guard(model=model, cal_scores=cal_scores, seed=seed)


def evaluate(guard: Guard, X_te, y_te, alphas=(0.01, 0.02, 0.05)) -> dict:
    """Plain PhishNet (cut-off 0.5) against PhishNet-Guard at each alpha, on the held-out test set."""
    p = guard.model.predict_proba(X_te)[:, 1]
    base = p >= 0.5
    n_ph = int(y_te.sum())
    row = {"test_rows": len(y_te), "phishing_in_test": n_ph,
           "phishnet_accuracy_%": (base == y_te).mean() * 100,
           "phishnet_missed_phishing": int((~base & (y_te == 1)).sum()),
           "phishnet_false_alarms": int((base & (y_te == 0)).sum())}
    row["phishnet_missed_rate_%"] = row["phishnet_missed_phishing"] / n_ph * 100
    for a in alphas:
        v, _ = guard.verdicts(X_te, a)
        safe, ph, chk = v == SAFE, v == PHISHING, v == CHECK
        decided = ~chk
        row[f"a{a}_missed_phishing"] = int((safe & (y_te == 1)).sum())
        row[f"a{a}_missed_rate_%"] = row[f"a{a}_missed_phishing"] / n_ph * 100
        row[f"a{a}_false_alarms"] = int((ph & (y_te == 0)).sum())
        row[f"a{a}_check_first_%"] = chk.mean() * 100
        row[f"a{a}_accuracy_on_decided_%"] = (((safe & (y_te == 0)) | (ph & (y_te == 1))).sum() / max(decided.sum(), 1)) * 100
    return row
