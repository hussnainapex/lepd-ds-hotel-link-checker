"""Week 3: train PhishNet + PhishNet-Guard once (seed 0, clean data) and save the model used by the app.
Also saves the held-out test records so the demo only shows websites the model never saw.
Run from the repository root:  python scripts/train.py"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.features import FEATURES  # noqa: E402
from lepd.guard import evaluate, fit_guard, split  # noqa: E402

SEED = 0
df = clean(load())
X_fit, y_fit, X_cal, y_cal, X_te, y_te = split(df, SEED)
t0 = time.perf_counter()
guard = fit_guard(X_fit, y_fit, X_cal, y_cal, SEED)
train_s = time.perf_counter() - t0

(ROOT / "models").mkdir(exist_ok=True)
model_path = ROOT / "models" / "phishnet_guard.joblib"
joblib.dump(guard, model_path, compress=3)

test = X_te.copy()
test["is_phishing"] = y_te
test.reset_index(drop=True).to_csv(ROOT / "results" / "demo_test_records.csv", index_label="record_id")

row = evaluate(guard, X_te, y_te)
row.update({"data": "clean", "seed": SEED, "fit_rows": len(y_fit), "calibration_rows": len(y_cal),
            "train_seconds": round(train_s, 1), "model_file_MB": round(model_path.stat().st_size / 1e6, 2)})
pd.DataFrame([row]).round(3).to_csv(ROOT / "results" / "week3_train_seed0.csv", index=False)
for k, v in row.items():
    print(f"{k:32s} {v:.3f}" if isinstance(v, float) else f"{k:32s} {v}")
print(f"saved {model_path.relative_to(ROOT)}, results/demo_test_records.csv, results/week3_train_seed0.csv")
print(f"features used: {len(FEATURES)}")
