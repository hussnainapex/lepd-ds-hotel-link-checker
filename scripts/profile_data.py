"""Week 1: data acquisition check. Verifies the downloaded UCI file and writes the data-quality evidence.
Run from the repository root:  python scripts/profile_data.py"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from lepd.data import RAW, load, profile, sha256  # noqa: E402
from lepd.features import FEATURES, LABEL  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = load(RAW)
p = profile(df)
digest = sha256(RAW)
stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

CHK = OUT / "data_checksum.txt"
if CHK.exists():  # every member must use the identical file
    expected = next(l.split(": ", 1)[1] for l in CHK.read_text(encoding="utf-8").splitlines() if l.startswith("sha256:"))
    if expected != digest:
        sys.exit(f"SHA-256 mismatch: expected {expected}, got {digest}. Download the file again (data/README.md).")
    print("SHA-256 matches results/data_checksum.txt")
else:
    CHK.write_text(
        f"file: data/raw/{RAW.name}\nsource: https://archive.ics.uci.edu/dataset/327/phishing+websites\n"
        f"size_bytes: {RAW.stat().st_size}\nsha256: {digest}\nchecked: {stamp}\n", encoding="utf-8")
pd.DataFrame(list(p.items()), columns=["check", "value"]).to_csv(OUT / "week1_data_profile.csv", index=False)

# value distribution of every feature (evidence that all values are -1/0/1 and how often each appears)
dist = pd.DataFrame({f: df[f].value_counts().reindex([-1, 0, 1], fill_value=0) for f in FEATURES + [LABEL]}).T
dist.columns = ["-1", "0", "1"]
dist.index.name = "feature"
dist.to_csv(OUT / "week1_feature_values.csv")

# leakage check: share of test rows whose 30 features also appear in the training part of an 80/20 split
from sklearn.model_selection import train_test_split  # noqa: E402

leak = []
for seed in range(10):
    tr, te = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=seed)
    seen = set(map(tuple, tr[FEATURES].values))
    leak.append({"seed": seed, "test_rows": len(te),
                 "test_rows_with_twin_in_train_%": round(sum(tuple(r) in seen for r in te[FEATURES].values) / len(te) * 100, 2)})
L = pd.DataFrame(leak)
L.to_csv(OUT / "week1_duplicate_leakage.csv", index=False)
p["test_rows_with_twin_in_train_% (mean of 10 splits, all rows)"] = round(L["test_rows_with_twin_in_train_%"].mean(), 2)
pd.DataFrame(list(p.items()), columns=["check", "value"]).to_csv(OUT / "week1_data_profile.csv", index=False)

print(f"sha256 {digest}")
for k, v in p.items():
    print(f"{k:55s} {v}")
print("saved results/data_checksum.txt, results/week1_data_profile.csv, results/week1_feature_values.csv")
