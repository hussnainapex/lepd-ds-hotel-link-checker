"""PhishNet 1.0 rebuild and PhishNet-AR (attack-resistant)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier


def phishnet(seed=0, gb_n=100, gb_lr=0.1, gb_depth=3, knn_k=5, dt_depth=None, C=0.0337, use_knn=True, cv=5):
    """PhishNet 1.0: Gradient Boosting + KNN + Decision Tree, stacked with Logistic Regression.
    Defaults = the paper (default base learners; Optuna-tuned C = 0.0337, solver saga)."""
    est = [("gb", GradientBoostingClassifier(n_estimators=gb_n, learning_rate=gb_lr, max_depth=gb_depth,
                                             random_state=seed))]
    if use_knn:
        est.append(("knn", KNeighborsClassifier(n_neighbors=knn_k)))
    est.append(("dt", DecisionTreeClassifier(max_depth=dt_depth, random_state=seed)))
    stack = StackingClassifier(estimators=est, cv=cv,
                               final_estimator=LogisticRegression(C=C, solver="saga", random_state=seed, max_iter=5000))
    return make_pipeline(MinMaxScaler(), stack)


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class TrustStack(BaseEstimator, ClassifierMixin):
    """PhishNet-AR's 'stack by trust'.

    PhishNet stacks three ALGORITHMS that all see the same features. TrustStack stacks two VIEWS of the site:
    one model sees only the easy-to-fake features, one sees only the hard-to-fake features. A logistic
    regression combines their scores and their product, so it can learn how much to trust each view and
    how to read disagreement ("looks clean, but the domain is suspicious")."""

    def __init__(self, easy, hard, seed=0, cv=3):
        self.easy, self.hard, self.seed, self.cv = easy, hard, seed, cv

    def _branch(self):
        return phishnet(self.seed, cv=self.cv)

    def _meta_features(self, pe, ph):
        le, lh = _logit(pe), _logit(ph)
        return np.column_stack([le, lh, le * lh])

    def fit(self, X, y):
        folds = StratifiedKFold(self.cv, shuffle=True, random_state=self.seed)
        pe = cross_val_predict(self._branch(), X[self.easy], y, cv=folds, method="predict_proba")[:, 1]
        ph = cross_val_predict(self._branch(), X[self.hard], y, cv=folds, method="predict_proba")[:, 1]
        self.easy_model_ = self._branch().fit(X[self.easy], y)
        self.hard_model_ = self._branch().fit(X[self.hard], y)
        self.meta_ = LogisticRegression(max_iter=1000).fit(self._meta_features(pe, ph), y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        pe = self.easy_model_.predict_proba(X[self.easy])[:, 1]
        ph = self.hard_model_.predict_proba(X[self.hard])[:, 1]
        return self.meta_.predict_proba(self._meta_features(pe, ph))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
