"""Feature-split sensitivity and explanations (Week 7 refinement). UCI, duplicates removed.

Part 1  Sensitivity of the easy / hard split. Borderline signs are moved between groups and the LEPD model and
        PhishNet 1.0 are tested again (5 splits, 80/20, same disguise as 02_attack_test.py; the attack always
        copies the signs that the split under test calls easy):
          main split                    21 easy / 9 hard
          SSL treated as hard           SSLfinal_State moved to hard (certificate issuer and age are checked)
          backlinks and WHOIS as easy   Links_pointing_to_page and Abnormal_URL moved to easy
Part 2  Explanations for one trained LEPD model (seed 0): SHAP values of each view model (permutation explainer,
        300 test rows, 100 background rows), the meta-model coefficients, and three worked test cases.
Writes results/split_sensitivity_{splits,summary}.csv, results/shap_easy_view.csv, results/shap_hard_view.csv,
results/meta_coefficients.csv, results/worked_cases.csv.
Run: python scripts/08_split_sensitivity_shap.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from src.data import ROOT, load_uci
from src.models import phishnet, TrustStack, _logit
from src.attacks import disguise, attack_aware

OUT = ROOT / "results"
X, y, EASY, HARD = load_uci()


def bal(X, y, seed):
    return RandomOverSampler(random_state=seed).fit_resample(X, y)


def variant(move_to_hard=(), move_to_easy=()):
    easy = [c for c in EASY if c not in move_to_hard] + list(move_to_easy)
    hard = [c for c in HARD if c not in move_to_easy] + list(move_to_hard)
    return easy, hard


SPLITS = {
    "main split (21 easy / 9 hard)": variant(),
    "SSL treated as hard (20 / 10)": variant(move_to_hard=["SSLfinal_State"]),
    "backlinks and WHOIS as easy (23 / 7)": variant(move_to_easy=["Links_pointing_to_page", "Abnormal_URL"]),
}

t0 = time.perf_counter()
rows = []
for sname, (easy, hard) in SPLITS.items():
    for seed in range(5):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
        rng = np.random.default_rng(seed)
        donors = Xtr[ytr == 0]
        ph = Xte[yte == 1]
        full = disguise(ph, easy, donors, np.random.default_rng(seed + 1000), p=1.0)
        for mname, fit in (("PhishNet 1.0", lambda: phishnet(seed).fit(*bal(Xtr, ytr, seed))),
                           ("LEPD model", lambda: TrustStack(easy, hard, seed).fit(*bal(*attack_aware(Xtr, ytr, easy, rng), seed)))):
            m = fit()
            p = m.predict(Xte)
            rows.append({"split": sname, "seed": seed, "model": mname,
                         "accuracy_%": (p == yte).mean() * 100,
                         "false_alarm_%": p[yte == 0].mean() * 100,
                         "caught_full_disguise_%": m.predict(full).mean() * 100})
        print(f"{sname:38s} seed {seed}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
R = pd.DataFrame(rows)
R.round(3).to_csv(OUT / "split_sensitivity_splits.csv", index=False)
S = R.groupby(["split", "model"], sort=False)[["accuracy_%", "false_alarm_%", "caught_full_disguise_%"]].agg(["mean", "std"])
S.columns = [f"{a} ({b})" for a, b in S.columns]
S.round(2).to_csv(OUT / "split_sensitivity_summary.csv")
print(S.round(2).to_string())

# ---- Part 2: explanations -------------------------------------------------------------------------------
seed = 0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
m = TrustStack(EASY, HARD, seed).fit(*bal(*attack_aware(Xtr, ytr, EASY, np.random.default_rng(seed)), seed))
bg = Xtr.sample(100, random_state=seed)
ev = Xte.sample(300, random_state=seed)
for view, cols, model in (("easy", EASY, m.easy_model_), ("hard", HARD, m.hard_model_)):
    f = lambda A, model=model, cols=cols: model.predict_proba(pd.DataFrame(A, columns=cols))[:, 1]   # noqa: E731
    ex = shap.explainers.Permutation(f, shap.maskers.Independent(bg[cols].values), feature_names=cols, seed=seed)
    sv = ex(ev[cols].values, max_evals=2 * len(cols) + 1, silent=True)
    pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv.values).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False).round(4).to_csv(OUT / f"shap_{view}_view.csv", index=False)
    print(view, "view SHAP done", flush=True)

coef = m.meta_.coef_[0]
pd.DataFrame({"meta_feature": ["easy-view log-odds (le)", "hard-view log-odds (lh)", "product (le x lh)", "intercept"],
              "coefficient": list(coef) + [m.meta_.intercept_[0]]}).round(4).to_csv(OUT / "meta_coefficients.csv", index=False)

# worked cases: a normal phishing site, the same site fully disguised, and a legitimate site
ph_idx = np.where(yte == 1)[0]
lg_idx = np.where(yte == 0)[0]
p_all = m.predict_proba(Xte)[:, 1]
i_ph = ph_idx[np.argmax(p_all[ph_idx])]
i_lg = lg_idx[np.argmin(p_all[lg_idx])]
dis = disguise(Xte.iloc[[i_ph]], EASY, Xtr[ytr == 0], np.random.default_rng(7), p=1.0)
pn = phishnet(seed).fit(*bal(Xtr, ytr, seed))
cases = []
for label, row in (("phishing test site", Xte.iloc[[i_ph]]), ("same site, fully disguised", dis),
                   ("legitimate test site", Xte.iloc[[i_lg]])):
    pe = m.easy_model_.predict_proba(row[EASY])[:, 1][0]
    ph_ = m.hard_model_.predict_proba(row[HARD])[:, 1][0]
    cases.append({"case": label, "easy_view_phishing_score": pe, "hard_view_phishing_score": ph_,
                  "lepd_phishing_score": m.predict_proba(row)[:, 1][0],
                  "phishnet_phishing_score": pn.predict_proba(row)[:, 1][0]})
pd.DataFrame(cases).round(3).to_csv(OUT / "worked_cases.csv", index=False)
print(pd.DataFrame(cases).round(3).to_string(index=False))
print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")
