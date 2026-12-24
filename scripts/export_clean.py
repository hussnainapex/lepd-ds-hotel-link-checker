"""Save the exact feature-only benchmark inputs. No raw addresses or titles."""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/phishnet_ar'))
from src.data import load_uci, load_phiusiil

DEST = ROOT / 'clean_data'
DEST.mkdir(exist_ok=True)
x,y,_,_ = load_uci()
dedup = x.assign(is_phishing=y)
clean = dedup.loc[~x.duplicated(keep=False)]
p,q,_,_ = load_phiusiil()
phi = p.assign(is_phishing=q)
for name, df, n in [('uci_dedup',dedup,5849),('uci_clean',clean,5721),('phi_features',phi,234651)]:
    if len(df)!=n or df.isna().any().any() or not set(df['is_phishing'])=={0,1}:
        raise ValueError(name+" failed the dataset check")
    df.to_csv(DEST / f'{name}.csv.gz', index=False, compression={'method':'gzip','compresslevel':3,'mtime':0})
    print(f"{name}: {n:,} rows, {len(df.columns)-1} features")
