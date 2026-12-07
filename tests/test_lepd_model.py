"""Week 6: tests for the LEPD model (feature split, disguise attack, attack-aware training, stack by trust,
CHECK FIRST layer on top, trust reason, command-line check)."""
import numpy as np
import pandas as pd
import pytest

from lepd.features import FEATURES
from lepd.guard import CHECK, PHISHING, SAFE
from lepd.lepd_model import EASY, HARD, TrustStack, attack_aware, disguise, fit_lepd_guard, trust_reason


def _toy(n=240, seed=0):
    """Small synthetic records: phishing has young domains (hard signs -1), legitimate has old ones (+1)."""
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = pd.DataFrame(rng.choice([-1, 0, 1], size=(n, len(FEATURES))), columns=FEATURES)
    for f in HARD:
        X[f] = np.where(y == 1, -1, 1)
        flip = rng.random(n) < 0.1
        X.loc[flip, f] = -X.loc[flip, f]
    return X, y


def test_feature_split_covers_all_30_signs_once():
    assert len(EASY) == 21 and len(HARD) == 9
    assert sorted(EASY + HARD) == sorted(FEATURES)


def test_full_disguise_copies_only_easy_signs():
    X, y = _toy()
    donors = X[y == 0]
    out = disguise(X[y == 1], donors, np.random.default_rng(1), p=1.0)
    assert (out[HARD].values == X[y == 1][HARD].values).all()          # hard-to-fake signs untouched
    donor_rows = {tuple(r) for r in donors[EASY].values}
    assert all(tuple(r) in donor_rows for r in out[EASY].values)         # easy signs come from one real donor


def test_attack_aware_training_keeps_labels_and_disguises_both_classes():
    X, y = _toy()
    Xa, ya = attack_aware(X, y, np.random.default_rng(2), copies=2)
    assert len(Xa) == 3 * len(X) and len(ya) == 3 * len(y)
    assert (ya == np.concatenate([y, y, y])).all()
    copy1 = Xa.iloc[len(X):2 * len(X)].reset_index(drop=True)
    for cls in (0, 1):                                                   # both classes really changed
        assert (copy1[y == cls][EASY].values != X[y == cls][EASY].values).any()


def test_trust_stack_learns_from_hard_signs_when_page_is_disguised():
    X, y = _toy()
    m = TrustStack(seed=0).fit(*attack_aware(X, y, np.random.default_rng(3)))
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(1), 1)
    dis = disguise(X[y == 1], X[y == 0], np.random.default_rng(4), p=1.0)
    assert m.predict(dis).mean() > 0.8                                   # disguised phishing still caught on toy data
    pe, ph = m.branch_scores(dis)
    assert ph.mean() > pe.mean()                                         # the hard-to-fake view carries the signal


def test_lepd_guard_gives_three_way_verdicts():
    X, y = _toy(seed=5)
    Xc, yc = _toy(n=120, seed=6)
    g = fit_lepd_guard(X, y, Xc, yc, seed=0)
    v, p = g.verdicts(Xc, alpha=0.05)
    assert set(v) <= {SAFE, CHECK, PHISHING} and len(p) == len(Xc)
    v_strict, _ = g.verdicts(Xc, alpha=0.0001)                           # tiny alpha: never a false SAFE
    assert not ((v_strict == SAFE) & (yc == 1)).any()


@pytest.mark.parametrize("pe, ph, expect", [(0.1, 0.9, "copied page"), (0.9, 0.1, "normal history"), (0.9, 0.9, None)])
def test_trust_reason(pe, ph, expect):
    r = trust_reason(pe, ph)
    assert (r is None) if expect is None else (expect in r)


def test_check_site_link_only(capsys):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_site.py"
    spec = importlib.util.spec_from_file_location("check_site", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--link", "https://admin.bookinq.com/login"]) == 0
    assert "VERDICT: PHISHING" in capsys.readouterr().out
