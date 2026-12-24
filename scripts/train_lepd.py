"""Week 6: train the LEPD model with the CHECK FIRST layer (seed 0, clean rows) and save it for check_site.py.

Same split as Week 3 (60% fit / 20% calibration / 20% test). Saves:
  models/lepd_guard.joblib + models/lepd_guard.sha256      (loaded only after the SHA-256 check)
  results/lepd_test_records.csv                            (held-out test websites, never seen in training)
  results/lepd_test_records_disguised.csv                  (the phishing test websites after a full page-clone disguise)
  results/week6_lepd_guard_seed0.csv                       (plain model and CHECK FIRST at alpha 5%, 2%, 1%)
Run from the repository root:  python scripts/train_lepd.py   (about 1 minute)"""
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lepd.data import clean, load  # noqa: E402
from lepd.guard import evaluate, split  # noqa: E402
from lepd.lepd_model import disguise, fit_lepd_guard  # noqa: E402

SEED = 0
df = clean(load())
X_fit, y_fit, X_cal, y_cal, X_te, y_te = split(df, SEED)
t0 = time.perf_counter()
guard = fit_lepd_guard(X_fit, y_fit, X_cal, y_cal, SEED)
train_s = time.perf_counter() - t0

model_path = ROOT / "models" / "lepd_guard.joblib"
model_path.parent.mkdir(exist_ok=True)
joblib.dump(guard, model_path, compress=3)
digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
model_path.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")

test = X_te.copy().reset_index(drop=True)
test["is_phishing"] = y_te
test.to_csv(ROOT / "results" / "lepd_test_records.csv", index_label="record_id")
ph = test[test["is_phishing"] == 1].drop(columns="is_phishing")
dis = disguise(ph, X_fit[y_fit == 0], np.random.default_rng(1000 + SEED), p=1.0)
dis.index = ph.index                      # keep the record_id of the original test website
dis["is_phishing"] = 1
dis.to_csv(ROOT / "results" / "lepd_test_records_disguised.csv", index_label="record_id")

rows = []
for name, X, y in [("normal test websites", X_te, y_te),
                   ("fully disguised phishing", dis.drop(columns="is_phishing"), np.ones(len(dis), dtype=int))]:
    r = {"test_set": name, **evaluate(guard, X, y)}
    rows.append(r)
out = pd.DataFrame(rows)
out["train_seconds"] = round(train_s, 1)
out["model_file_MB"] = round(model_path.stat().st_size / 1e6, 2)
out.round(3).to_csv(ROOT / "results" / "week6_lepd_guard_seed0.csv", index=False)
print(out.round(2).T.to_string())
print(f"saved {model_path.relative_to(ROOT)} (SHA-256 {digest[:16]}...), results/lepd_test_records*.csv, "
      "results/week6_lepd_guard_seed0.csv")
