"""Week 6: PhishNet-Guard (Week 3 to 5 Check B) against LEPD-Guard (Week 6 Check B), with the CHECK FIRST layer.

Clean rows, 5 random 60/20/20 splits (seeds 0 to 4). For each split the phishing websites of the test part are also
fully disguised (all 21 easy-to-fake signs copied from real legitimate training websites). Reported per model, test
set and alpha: phishing shown as SAFE (missed), share sent to CHECK FIRST, accuracy on the websites that were decided.
The disguised websites break the conformal assumption (new websites look like the calibration websites), so the
alpha guarantee is not expected to hold there: this shows how much protection is left.
Run from the repository root:  python scripts/lepd_guard_eval.py   (about 5 minutes)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.guard import evaluate, fit_guard, split  # noqa: E402
from lepd.lepd_model import disguise, fit_lepd_guard  # noqa: E402

data = clean(load())
rows = []
for seed in range(5):
    X_fit, y_fit, X_cal, y_cal, X_te, y_te = split(data, seed)
    dis = disguise(X_te[y_te == 1], X_fit[y_fit == 0], np.random.default_rng(1000 + seed), p=1.0)
    ones = np.ones(len(dis), dtype=int)
    for mname, fit in [("PhishNet-Guard", fit_guard), ("LEPD-Guard", fit_lepd_guard)]:
        g = fit(X_fit, y_fit, X_cal, y_cal, seed)
        for tname, X, y in [("normal test websites", X_te, y_te), ("fully disguised phishing", dis, ones)]:
            rows.append({"seed": seed, "model": mname, "test_set": tname, **evaluate(g, X, y)})
        print(seed, mname, "done", flush=True)

res = pd.DataFrame(rows)
res.round(3).to_csv(ROOT / "results" / "week6_lepd_guard_5splits.csv", index=False)
cols = ["phishnet_accuracy_%", "phishnet_missed_rate_%"] + [f"a{a}_{k}" for a in (0.05, 0.02, 0.01)
                                                           for k in ("missed_rate_%", "check_first_%", "accuracy_on_decided_%")]
summ = res.groupby(["test_set", "model"], sort=False)[cols].mean().round(2)
summ.to_csv(ROOT / "results" / "week6_lepd_guard_summary.csv")
print(summ.T.to_string())
