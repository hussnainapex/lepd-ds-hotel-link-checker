"""Week 3: speed and size check for objective P7 (verdict < 1 s, model < 5 MB, link check offline).
Run from the repository root after train.py:  python scripts/measure_speed.py"""
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import sklearn.ensemble, sklearn.neighbors, sklearn.tree, sklearn.linear_model, sklearn.preprocessing  # noqa: E402,F401  (library import is not part of the model load)
import pandas as pd  # noqa: E402

from lepd.features import FEATURES  # noqa: E402
from lepd.lookalike import SCENARIOS, check, load_trusted  # noqa: E402
from lepd.verdict import combine  # noqa: E402

MODEL = ROOT / "models" / "phishnet_guard.joblib"
RECORDS = ROOT / "results" / "demo_test_records.csv"
REPEAT = 200

trusted = load_trusted()
rows = []

# Check A + verdict engine on the 8 hotel scenarios (text only, no network)
t0 = time.perf_counter()
for _ in range(REPEAT):
    for _sid, _d, link, _e in SCENARIOS:
        combine(link_result=check(link, trusted))
n = REPEAT * len(SCENARIOS)
rows.append(["link check + verdict (Check A)", n, 1000 * (time.perf_counter() - t0) / n])

# model load (once, when the app starts)
t0 = time.perf_counter()
guard = joblib.load(MODEL)
rows.append(["model load (app start, once)", 1, 1000 * (time.perf_counter() - t0)])

# Check B + verdict engine on single website records, as in the app
recs = pd.read_csv(RECORDS).head(100)
t0 = time.perf_counter()
for _, rec in recs.iterrows():
    labels, p = guard.verdicts(rec[FEATURES].to_frame().T.astype(int), 0.01)
    combine(guard_label=labels[0], record=rec[FEATURES].to_dict(), p_phish=float(p[0]))
rows.append(["website record check + verdict (Check B)", len(recs), 1000 * (time.perf_counter() - t0) / len(recs)])

out = pd.DataFrame(rows, columns=["operation", "runs", "mean_ms"])
out["mean_ms"] = out["mean_ms"].round(2)
out["target"] = ["< 1000 ms", "-", "< 1000 ms"]
out["model_file_MB"] = round(MODEL.stat().st_size / 1e6, 2)
out["machine"] = f"{platform.system()} {platform.release()}, Python {platform.python_version()}"
out.to_csv(ROOT / "results" / "week3_speed.csv", index=False)
print(out.to_string(index=False))
