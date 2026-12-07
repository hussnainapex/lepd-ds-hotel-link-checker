"""Week 6: the LEPD model, an attack-resistant version of PhishNet 1.0 (Check B from Week 6 on).

Idea: a phisher can copy the parts of a legitimate website that are under their own control (link shape, a free
HTTPS certificate, the page code), but not the signals that come from outside the site (domain age, registration,
DNS, traffic, search engines, blacklists). PhishNet 1.0 treats all 30 signs the same and is never tested against
such a disguise. The LEPD model changes two things:

1. Stack by trust: one PhishNet-style stack sees only the 21 easy-to-fake signs, another only the 9 hard-to-fake
   signs. A Logistic Regression trained on their out-of-fold scores (and the product of the two) learns how much to
   trust each view and how to read disagreement ("the page looks clean, but the domain is young").
2. Attack-aware training: the training data also holds copies of every website, phishing AND legitimate, whose
   easy-to-fake signs are replaced (probability 0.5) by those of a random real legitimate website. Treating both
   classes the same stops the shortcut "looks perfectly clean = phishing".

The conformal CHECK FIRST layer of Week 3 (guard.Guard) is kept on top. The team's experiment package (attack test
on two datasets, tuning, significance tests) is in experiments/phishnet_ar/."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .features import FEATURES
from .guard import Guard, phishnet

# Easy to fake: the phisher controls these on their own site.
EASY = ["having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol", "double_slash_redirecting",
        "Prefix_Suffix", "having_Sub_Domain", "HTTPS_token", "port", "SSLfinal_State", "Favicon", "Request_URL",
        "URL_of_Anchor", "Links_in_tags", "SFH", "Submitting_to_email", "Redirect", "on_mouseover", "RightClick",
        "popUpWidnow", "Iframe"]
# Hard to fake: come from outside the site.
HARD = ["Domain_registeration_length", "Abnormal_URL", "age_of_domain", "DNSRecord", "web_traffic", "Page_Rank",
        "Google_Index", "Links_pointing_to_page", "Statistical_report"]
if sorted(EASY + HARD) != sorted(FEATURES) or set(EASY) & set(HARD):
    raise ValueError("EASY and HARD must split the 30 features exactly once")


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class TrustStack(BaseEstimator, ClassifierMixin):
    """Stack by trust: one branch per view (easy / hard signs), Logistic Regression on out-of-fold branch scores."""

    def __init__(self, easy=tuple(EASY), hard=tuple(HARD), seed: int = 0, cv: int = 3):
        self.easy, self.hard, self.seed, self.cv = easy, hard, seed, cv

    def _branch(self):
        return phishnet(self.seed)           # Week 5 PhishNet rebuild (over-sampling inside the base learners)

    @staticmethod
    def _meta(pe, ph):
        le, lh = _logit(pe), _logit(ph)
        return np.column_stack([le, lh, le * lh])

    def fit(self, X, y):
        easy, hard = list(self.easy), list(self.hard)
        folds = StratifiedKFold(self.cv, shuffle=True, random_state=self.seed)
        pe = cross_val_predict(self._branch(), X[easy], y, cv=folds, method="predict_proba")[:, 1]
        ph = cross_val_predict(self._branch(), X[hard], y, cv=folds, method="predict_proba")[:, 1]
        self.easy_model_ = self._branch().fit(X[easy], y)
        self.hard_model_ = self._branch().fit(X[hard], y)
        self.meta_ = LogisticRegression(max_iter=1000, random_state=self.seed).fit(self._meta(pe, ph), y)
        self.classes_ = np.array([0, 1])
        return self

    def branch_scores(self, X):
        """Phishing score of the easy-to-fake view and of the hard-to-fake view."""
        return (self.easy_model_.predict_proba(X[list(self.easy)])[:, 1],
                self.hard_model_.predict_proba(X[list(self.hard)])[:, 1])

    def predict_proba(self, X):
        p = self.meta_.predict_proba(self._meta(*self.branch_scores(X)))[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def disguise(X: pd.DataFrame, donors: pd.DataFrame, rng, p: float = 1.0, easy=EASY) -> pd.DataFrame:
    """Page-clone attack: copy easy-to-fake signs (each with probability p) from random real legitimate websites."""
    X = X.copy().reset_index(drop=True)
    d = donors.sample(len(X), replace=True, random_state=int(rng.integers(1_000_000_000))).reset_index(drop=True)
    mask = rng.random((len(X), len(easy))) < p
    for j, c in enumerate(easy):
        X.loc[mask[:, j], c] = d.loc[mask[:, j], c].values
    return X


def attack_aware(X: pd.DataFrame, y, rng, copies: int = 2, p: float = 0.5, easy=EASY):
    """Training rows plus `copies` disguised copies of EVERY row (both classes); labels are unchanged."""
    y = np.asarray(y)
    donors = X[y == 0]
    parts, ys = [X.reset_index(drop=True)], [y]
    for _ in range(copies):
        parts.append(disguise(X, donors, rng, p, easy))
        ys.append(y)
    return pd.concat(parts, ignore_index=True), np.concatenate(ys)


def fit_lepd_guard(X_fit, y_fit, X_cal, y_cal, seed: int = 0) -> Guard:
    """LEPD model trained with attack-aware training, then the Week 3 conformal layer calibrated on X_cal."""
    Xa, ya = attack_aware(X_fit, y_fit, np.random.default_rng(seed))
    model = TrustStack(seed=seed).fit(Xa, ya)
    p_cal = model.predict_proba(X_cal)
    y_cal = np.asarray(y_cal)
    return Guard(model=model, cal_scores={c: 1 - p_cal[y_cal == c, c] for c in (0, 1)}, seed=seed)


def trust_reason(p_easy: float, p_hard: float) -> str | None:
    """Plain-English reason when the two views disagree (shown to staff before the individual signs)."""
    if p_easy < 0.5 <= p_hard:
        return ("The page itself looks like a normal website, but signals from outside the site (for example "
                "domain age, traffic or Google listing) point to phishing. Treat it as a copied page.")
    if p_hard < 0.5 <= p_easy:
        return "The domain has a normal history, but the page itself shows phishing warning signs."
    return None
