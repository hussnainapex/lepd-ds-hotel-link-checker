"""Attack test: PhishNet vs attack-aware training vs PhishNet-AR, on PhishNet dataset (UCI) and PhiUSIIL (larger dataset).
Writes results/attack_test_splits.csv and results/attack_test_summary.csv.
Run: python scripts/02_attack_test.py [n_splits_uci] [n_splits_phiusiil] [phiusiil_sample]"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from src.data import ROOT, load_uci, load_phiusiil
from src.models import phishnet, TrustStack
from src.attacks import disguise, attack_aware

N_UCI = int(sys.argv[1]) if len(sys.argv) > 1 else 10
N_PHI = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PHI_SAMPLE = int(sys.argv[3]) if len(sys.argv) > 3 else 10000


def balance(X, y, seed):
    return RandomOverSampler(random_state=seed).fit_resample(X, y)


def models(easy, hard, seed):
    return {
        "PhishNet": lambda X, y: phishnet(seed).fit(*balance(X, y, seed)),
        "PhishNet + attack-aware training": lambda X, y: phishnet(seed).fit(
            *balance(*attack_aware(X, y, easy, np.random.default_rng(seed)), seed)),
        "PhishNet-AR (stack by trust + attack-aware)": lambda X, y: TrustStack(easy, hard, seed).fit(
            *balance(*attack_aware(X, y, easy, np.random.default_rng(seed)), seed)),
    }


rows = []
for dname, loader, n in [("PhishNet dataset (UCI)", lambda s: load_uci(), N_UCI),
                         ("PhiUSIIL (larger dataset)", lambda s: load_phiusiil(sample=PHI_SAMPLE, seed=s), N_PHI)]:
    for seed in range(n):
        X, y, easy, hard = loader(seed)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        donors = Xtr[ytr == 0]
        rng = np.random.default_rng(1000 + seed)
        ph_te, lg_te = Xte[yte == 1], Xte[yte == 0]
        partial = disguise(ph_te, easy, donors, rng, p=0.5)
        full = disguise(ph_te, easy, donors, rng, p=1.0)
        legit_cloned = disguise(lg_te, easy, donors, rng, p=1.0)   # sanity check: must stay legitimate
        for mname, fit in models(easy, hard, seed).items():
            t0 = time.time(); m = fit(Xtr, ytr); t_train = time.time() - t0
            t0 = time.time(); p = m.predict(Xte); t_pred = (time.time() - t0) / len(Xte) * 1000
            rows.append({
                "dataset": dname, "seed": seed, "model": mname,
                "accuracy_%": (p == yte).mean() * 100,
                "false_alarm_%": p[yte == 0].mean() * 100,
                "phishing_caught_no_attack_%": p[yte == 1].mean() * 100,
                "phishing_caught_partial_attack_%": m.predict(partial).mean() * 100,
                "phishing_caught_full_attack_%": m.predict(full).mean() * 100,
                "false_alarm_on_cloned_legit_%": m.predict(legit_cloned).mean() * 100,
                "train_s": t_train, "predict_ms_per_1000_sites": t_pred * 1000,
            })
            r = rows[-1]
            print(f"{dname} seed {seed} {mname[:30]:30s} acc {r['accuracy_%']:.2f}  full-attack caught "
                  f"{r['phishing_caught_full_attack_%']:.1f}  train {t_train:.0f}s", flush=True)

res = pd.DataFrame(rows)
res.to_csv(ROOT / "results" / "attack_test_splits.csv", index=False)
summ = res.groupby(["dataset", "model"], sort=False).mean(numeric_only=True).drop(columns="seed").round(2)
summ.to_csv(ROOT / "results" / "attack_test_summary.csv")
print(summ.T.to_string())
