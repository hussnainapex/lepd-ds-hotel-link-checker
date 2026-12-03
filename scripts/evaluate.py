"""Validation of Check B over 10 random splits, on all rows and on clean rows.
Run from the repository root:  python scripts/evaluate.py [week3|week5]   (about 5 to 10 minutes on a laptop)
The label only names the output files, so the Week 3 results stay next to the refined Week 5 results."""
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.guard import evaluate, fit_guard, split  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "week3"
raw = load()
rows = []
t0 = time.perf_counter()
for name, data in (("all rows", raw), ("clean rows", clean(raw))):
    for seed in range(10):
        X_fit, y_fit, X_cal, y_cal, X_te, y_te = split(data, seed)
        g = fit_guard(X_fit, y_fit, X_cal, y_cal, seed)
        r = evaluate(g, X_te, y_te)
        r.update({"data": name, "seed": seed})
        rows.append(r)
        print(f"{name:10s} seed {seed}: PhishNet missed {r['phishnet_missed_phishing']:3d}, "
              f"Guard(1%) missed {r['a0.01_missed_phishing']:3d}, check-first {r['a0.01_check_first_%']:.1f}%")
R = pd.DataFrame(rows)
cols = ["data", "seed"] + [c for c in R.columns if c not in ("data", "seed")]
R[cols].round(3).to_csv(ROOT / "results" / f"{TAG}_guard_10splits.csv", index=False)
S = R.drop(columns="seed").groupby("data").agg(["mean", "max"]).round(2)
S.columns = [f"{a} ({b})" for a, b in S.columns]
S.T.to_csv(ROOT / "results" / f"{TAG}_guard_summary.csv")
print(S.T.to_string())
print(f"done in {(time.perf_counter() - t0) / 60:.1f} min; saved results/{TAG}_guard_10splits.csv and results/{TAG}_guard_summary.csv")
