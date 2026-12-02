"""Load, check and clean the UCI Phishing Websites dataset (id 327).
The raw file is never committed to Git; data/README.md says where to download it."""
import hashlib
from pathlib import Path

import pandas as pd
from scipy.io import arff

from .features import FEATURES, LABEL

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "Training Dataset.arff"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path = RAW) -> pd.DataFrame:
    """Read the ARFF file and return integer columns (30 features + Result)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See data/README.md for the download link.")
    raw, _ = arff.loadarff(path)
    df = pd.DataFrame(raw).apply(lambda c: c.astype(str).astype(int))
    missing = [c for c in FEATURES + [LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected file layout, missing columns: {missing}")
    allowed = {-1, 0, 1}
    bad = [c for c in df.columns if not set(df[c].unique()) <= allowed]
    if bad:
        raise ValueError(f"Values outside -1/0/1 in columns: {bad}")
    return df[FEATURES + [LABEL]]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows and every row whose 30 features also appear with the opposite label."""
    d = df.drop_duplicates()
    n_labels = d.groupby(FEATURES)[LABEL].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    keep = [tuple(r) not in conflicting for r in d[FEATURES].itertuples(index=False, name=None)]
    return d[keep].reset_index(drop=True)


def profile(df: pd.DataFrame) -> dict:
    """Numbers used in the Week 1 data-quality evidence."""
    dedup = df.drop_duplicates()
    feats_unique = df.drop_duplicates(subset=FEATURES)
    clean_df = clean(df)
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "phishing_rows (Result=-1)": int((df[LABEL] == -1).sum()),
        "legitimate_rows (Result=1)": int((df[LABEL] == 1).sum()),
        "exact_duplicate_rows": len(df) - len(dedup),
        "unique_rows": len(dedup),
        "unique_feature_patterns": len(feats_unique),
        "conflicting_patterns (same features, both labels)": len(dedup) - len(feats_unique),
        "clean_rows (unique, no conflicts)": len(clean_df),
    }
