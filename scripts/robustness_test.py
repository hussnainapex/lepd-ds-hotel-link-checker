"""Week 5: robustness of Check B to noisy website records (risk R2, objective P2).

A real website record can be wrong in a few of its 30 signs (a lookup fails, a sign is read late). For each test
website we change k randomly chosen signs to another value that the sign can take (k = 0, 1, 2, 3, 5) and measure
how often phishing is shown as SAFE by plain PhishNet and by PhishNet-Guard at alpha = 1% and 2%.
Clean rows, 5 random splits (seeds 0 to 4). The calibration rows are NOT changed, so this tests what happens when
new websites look a little different from the calibration data (the conformal guarantee assumes they do not).
Run from the repository root:  python scripts/robustness_test.py   (about 2 minutes)"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.features import FEATURES  # noqa: E402
from lepd.guard import CHECK, SAFE, fit_guard, split  # noqa: E402

data = clean(load())
values = {f: sorted(data[f].unique()) for f in FEATURES}
rows = []
for seed in range(5):
    X_fit, y_fit, X_cal, y_cal, X_te, y_te = split(data, seed)
    g = fit_guard(X_fit, y_fit, X_cal, y_cal, seed)
    rng = np.random.default_rng(100 + seed)
    n_ph = int(y_te.sum())
    for k in (0, 1, 2, 3, 5):
        X = X_te.copy().reset_index(drop=True)
        for i in range(len(X)):
            for f in rng.choice(FEATURES, size=k, replace=False):
                X.at[i, f] = rng.choice([v for v in values[f] if v != X.at[i, f]])
        p = g.model.predict_proba(X)[:, 1]
        row = {"seed": seed, "signs_changed": k,
               "phishnet_missed_rate_%": ((p < 0.5) & (y_te == 1)).sum() / n_ph * 100,
               "phishnet_accuracy_%": ((p >= 0.5) == y_te).mean() * 100}
        for a in (0.01, 0.02):
            v, _ = g.verdicts(X, a)
            row[f"a{a}_missed_rate_%"] = ((v == SAFE) & (y_te == 1)).sum() / n_ph * 100
            row[f"a{a}_check_first_%"] = (v == CHECK).mean() * 100
        rows.append(row)
        print(f"seed {seed} k={k}: PhishNet missed {row['phishnet_missed_rate_%']:.2f}%, "
              f"Guard 1% missed {row['a0.01_missed_rate_%']:.2f}%, check-first {row['a0.01_check_first_%']:.1f}%")
R = pd.DataFrame(rows).round(3)
R.to_csv(ROOT / "results" / "week5_robustness_runs.csv", index=False)
S = R.drop(columns="seed").groupby("signs_changed").agg(["mean", "max"]).round(2)
S.columns = [f"{a} ({b})" for a, b in S.columns]
S.to_csv(ROOT / "results" / "week5_robustness_summary.csv")
print(S.to_string())
