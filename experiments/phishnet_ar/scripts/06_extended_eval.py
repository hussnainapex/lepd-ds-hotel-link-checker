"""Extended evaluation (Week 7 refinement).

Same datasets, splits, donors and disguise as 02_attack_test.py (UCI: 10 splits; PhiUSIIL: 5 splits of a
10,000-row sample), plus:
  * all metrics on the clean test set: accuracy, precision, recall, F1, false-alarm rate, ROC-AUC, confusion matrix
  * ablation: hard-features-only PhishNet, stack by trust without attack-aware training
  * matched false-alarm comparison: detection under full disguise when every model works at the same
    false-alarm rate (PhishNet's own rate at the 0.5 cut-off, and 1%)
  * detection against disguise strength p = 0, 0.25, 0.5, 0.75, 1
  * attacks the models were NOT trained on:
      - other donor pool: legitimate donors taken from the TEST part (never seen in training)
      - full disguise plus 1 or 2 faked hard signs
      - greedy score-guided attack: the attacker changes easy signs one at a time, each time picking the change
        that lowers the model's phishing score most, until the site is passed as legitimate (budget: all easy
        signs; 200 phishing test sites per split; first 3 splits)
  * ROC curve points (seed 0) for clean and fully disguised test sets
Writes results/extended_*.csv.
Run: python scripts/06_extended_eval.py [n_splits_uci] [n_splits_phiusiil] [phiusiil_sample]"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from src.data import ROOT, load_uci, load_phiusiil
from src.models import phishnet, TrustStack
from src.attacks import disguise, attack_aware

N_UCI = int(sys.argv[1]) if len(sys.argv) > 1 else 10
N_PHI = int(sys.argv[2]) if len(sys.argv) > 2 else 5
PHI_SAMPLE = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
GREEDY_SPLITS, GREEDY_ROWS = 3, 200
OUT = ROOT / "results"


def balance(X, y, seed):
    return RandomOverSampler(random_state=seed).fit_resample(X, y)


class Cols:
    """Wraps a model that uses only some columns."""
    def __init__(self, m, cols):
        self.m, self.cols = m, cols

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.cols])


def models(easy, hard, seed):
    rng = lambda: np.random.default_rng(seed)
    return {
        "PhishNet 1.0": lambda X, y: phishnet(seed).fit(*balance(X, y, seed)),
        "Hard features only": lambda X, y: Cols(phishnet(seed).fit(*balance(X[hard], y, seed)), hard),
        "Stack by trust only": lambda X, y: TrustStack(easy, hard, seed).fit(*balance(X, y, seed)),
        "Attack-aware training only": lambda X, y: phishnet(seed).fit(*balance(*attack_aware(X, y, easy, rng()), seed)),
        "LEPD model": lambda X, y: TrustStack(easy, hard, seed).fit(*balance(*attack_aware(X, y, easy, rng()), seed)),
    }


def score(m, X):
    return m.predict_proba(X)[:, 1]


def greedy(m, X, easy, donors, rng, legit_vals):
    """Score-guided greedy attack. Returns the share of rows still flagged as phishing (score >= 0.5)."""
    X = X.copy().reset_index(drop=True)
    d = donors.sample(len(X), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    alive = np.ones(len(X), dtype=bool)
    s = score(m, X)
    alive &= s >= 0.5
    for _ in range(len(easy)):
        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        best_s, best = s[idx].copy(), [None] * len(idx)
        for c in easy:
            vals = legit_vals[c] if legit_vals[c] is not None else [None]
            for v in vals:
                Xc = X.loc[idx].copy()
                Xc[c] = d.loc[idx, c].values if v is None else v
                sc = score(m, Xc)
                better = sc < best_s
                best_s[better] = sc[better]
                for k in np.where(better)[0]:
                    best[k] = (c, Xc.iloc[k][c])
        changed = False
        for k, i in enumerate(idx):
            if best[k] is not None:
                X.at[i, best[k][0]] = best[k][1]; s[i] = best_s[k]; changed = True
        alive = s >= 0.5
        if not changed:
            break
    return alive.mean() * 100


rows, conf, roc_pts, curve, greedy_rows = [], [], [], [], []
for dname, loader, n in [("UCI", lambda s: load_uci(), N_UCI),
                         ("PhiUSIIL", lambda s: load_phiusiil(sample=PHI_SAMPLE, seed=s), N_PHI)]:
    for seed in range(n):
        X, y, easy, hard = loader(seed)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        donors = Xtr[ytr == 0]
        rng = np.random.default_rng(1000 + seed)                       # same draws as 02_attack_test.py
        ph_te, lg_te = Xte[yte == 1], Xte[yte == 0]
        partial = disguise(ph_te, easy, donors, rng, p=0.5)
        full = disguise(ph_te, easy, donors, rng, p=1.0)
        rng2 = np.random.default_rng(5000 + seed)
        test_donors = lg_te                                              # unseen donor pool
        full_other = disguise(ph_te, easy, test_donors, rng2, p=1.0)
        fake1 = disguise(full, hard, donors, rng2, p=1 / len(hard))      # about 1 hard sign faked as well
        fake2 = disguise(full, hard, donors, rng2, p=2 / len(hard))      # about 2 hard signs
        strength = {p: disguise(ph_te, easy, donors, np.random.default_rng(9000 + seed), p=p) for p in (0.25, 0.75)}
        legit_vals = {c: (sorted(Xtr.loc[ytr == 0, c].unique()) if Xtr[c].nunique() <= 3 else None) for c in easy}
        for mname, fit in models(easy, hard, seed).items():
            t0 = time.time(); m = fit(Xtr, ytr); t_train = time.time() - t0
            s_te = score(m, Xte); p_te = (s_te >= 0.5).astype(int)
            tp = int(((p_te == 1) & (yte == 1)).sum()); fp = int(((p_te == 1) & (yte == 0)).sum())
            fn = int(((p_te == 0) & (yte == 1)).sum()); tn = int(((p_te == 0) & (yte == 0)).sum())
            s_full = score(m, full); s_lg = s_te[yte == 0]
            r = {"dataset": dname, "seed": seed, "model": mname,
                 "accuracy_%": (tp + tn) / len(yte) * 100,
                 "precision_%": tp / max(tp + fp, 1) * 100, "recall_%": tp / max(tp + fn, 1) * 100,
                 "f1_%": 2 * tp / max(2 * tp + fp + fn, 1) * 100, "false_alarm_%": fp / max(fp + tn, 1) * 100,
                 "roc_auc_clean": roc_auc_score(yte, s_te),
                 "roc_auc_full_disguise": roc_auc_score(np.r_[np.zeros(len(s_lg)), np.ones(len(s_full))], np.r_[s_lg, s_full]),
                 "caught_partial_%": (score(m, partial) >= 0.5).mean() * 100,
                 "caught_full_%": (s_full >= 0.5).mean() * 100,
                 "caught_full_other_donors_%": (score(m, full_other) >= 0.5).mean() * 100,
                 "caught_full_plus_1_hard_%": (score(m, fake1) >= 0.5).mean() * 100,
                 "caught_full_plus_2_hard_%": (score(m, fake2) >= 0.5).mean() * 100,
                 "train_s": t_train}
            for tag, q in (("fa1", 0.99), ("fa5", 0.95)):
                t = np.quantile(s_lg, q)
                r[f"caught_full_at_{tag}_%"] = (s_full > t).mean() * 100
            rows.append(r)
            conf.append({"dataset": dname, "seed": seed, "model": mname, "TP": tp, "FP": fp, "FN": fn, "TN": tn})
            for p_, Xs in ((0.0, ph_te), (0.25, strength[0.25]), (0.5, partial), (0.75, strength[0.75]), (1.0, full)):
                curve.append({"dataset": dname, "seed": seed, "model": mname, "p": p_, "caught_%": (score(m, Xs) >= 0.5).mean() * 100})
            if seed == 0:
                for setname, yy, ss in (("clean", yte, s_te), ("full disguise", np.r_[np.zeros(len(s_lg)), np.ones(len(s_full))], np.r_[s_lg, s_full])):
                    fpr, tpr, _ = roc_curve(yy, ss)
                    for a, b in zip(fpr, tpr):
                        roc_pts.append({"dataset": dname, "model": mname, "test_set": setname, "fpr": a, "tpr": b})
            if seed < GREEDY_SPLITS and mname in ("PhishNet 1.0", "Hard features only", "Attack-aware training only", "LEPD model"):
                sub = ph_te.sample(min(GREEDY_ROWS, len(ph_te)), random_state=seed)
                g = greedy(m, sub, easy, donors, np.random.default_rng(7000 + seed), legit_vals)
                greedy_rows.append({"dataset": dname, "seed": seed, "model": mname, "caught_greedy_%": g})
            print(f"{dname} {seed} {mname:28s} acc {r['accuracy_%']:.2f} f1 {r['f1_%']:.2f} auc {r['roc_auc_clean']:.4f} "
                  f"full {r['caught_full_%']:.1f} @fa5 {r['caught_full_at_fa5_%']:.1f} other {r['caught_full_other_donors_%']:.1f} "
                  f"+2hard {r['caught_full_plus_2_hard_%']:.1f} {t_train:.0f}s", flush=True)
        # save as we go
        res = pd.DataFrame(rows); res.to_csv(OUT / "extended_splits.csv", index=False)
        pd.DataFrame(conf).to_csv(OUT / "extended_confusion_splits.csv", index=False)
        pd.DataFrame(curve).to_csv(OUT / "extended_strength_splits.csv", index=False)
        pd.DataFrame(roc_pts).to_csv(OUT / "extended_roc_seed0.csv", index=False)
        pd.DataFrame(greedy_rows).to_csv(OUT / "extended_greedy_splits.csv", index=False)

res = pd.DataFrame(rows)
g = res.drop(columns="seed").groupby(["dataset", "model"], sort=False)
summ = g.mean().round(2).join(g.std().round(2).add_suffix("_std"))
summ.to_csv(OUT / "extended_summary.csv")
pd.DataFrame(conf).drop(columns="seed").groupby(["dataset", "model"], sort=False).sum().to_csv(OUT / "extended_confusion_total.csv")
pd.DataFrame(curve).drop(columns="seed").groupby(["dataset", "model", "p"], sort=False).mean().round(2).to_csv(OUT / "extended_strength_summary.csv")
pd.DataFrame(greedy_rows).drop(columns="seed").groupby(["dataset", "model"], sort=False).agg(["mean", "std"]).round(2).to_csv(OUT / "extended_greedy_summary.csv")
print(summ.to_string())
