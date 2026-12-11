"""Week 7: CHECK FIRST workload by class. For PhishNet-Guard and LEPD-Guard, at alpha = 1%, 2% and 5%:
share of LEGITIMATE test websites sent to CHECK FIRST (staff workload), share of PHISHING websites shown as SAFE,
and the same for fully disguised phishing. Clean rows, same 5 splits (60/20/20) as lepd_guard_eval.py.
Run from the repository root:  python scripts/check_first_workload.py   (about 5 minutes)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.guard import fit_guard, split  # noqa: E402
from lepd.lepd_model import disguise, fit_lepd_guard  # noqa: E402

data = clean(load())
rows = []
for seed in range(5):
    X_fit, y_fit, X_cal, y_cal, X_te, y_te = split(data, seed)
    dis = disguise(X_te[y_te == 1], X_fit[y_fit == 0], np.random.default_rng(1000 + seed), p=1.0)
    for mname, fit in [("PhishNet-Guard", fit_guard), ("LEPD-Guard", fit_lepd_guard)]:
        g = fit(X_fit, y_fit, X_cal, y_cal, seed)
        for alpha in (0.01, 0.02, 0.05):
            v_te, _ = g.verdicts(X_te, alpha)
            v_dis, _ = g.verdicts(dis, alpha)
            v_te = np.asarray(v_te); v_dis = np.asarray(v_dis)
            rows.append({"seed": seed, "model": mname, "alpha": alpha,
                         "legit_sent_to_check_first_%": (v_te[y_te == 0] == "CHECK FIRST").mean() * 100,
                         "legit_shown_phishing_%": (v_te[y_te == 0] == "PHISHING").mean() * 100,
                         "phishing_shown_safe_%": (v_te[y_te == 1] == "SAFE").mean() * 100,
                         "phishing_sent_to_check_first_%": (v_te[y_te == 1] == "CHECK FIRST").mean() * 100,
                         "disguised_phishing_shown_safe_%": (v_dis == "SAFE").mean() * 100,
                         "disguised_phishing_sent_to_check_first_%": (v_dis == "CHECK FIRST").mean() * 100})
        print(seed, mname, "done", flush=True)

res = pd.DataFrame(rows)
res.round(3).to_csv(ROOT / "results" / "week7_check_first_workload_5splits.csv", index=False)
summ = res.drop(columns="seed").groupby(["model", "alpha"], sort=False).mean().round(2)
summ.to_csv(ROOT / "results" / "week7_check_first_workload_summary.csv")
print(summ.to_string())
