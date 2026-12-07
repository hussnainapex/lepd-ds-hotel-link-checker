"""Whole-model tuning: PhishNet tuned only the meta-learner's C. Here multi-objective Optuna (NSGA-II) tunes
every model in the stack, and whether to keep KNN, for two goals at once: accuracy (up) and prediction time (down).
Then the tuned model is compared with PhishNet's settings over 10 splits with a corrected paired t-test.
Writes results/tuning_trials.csv, results/tuning_pareto.csv, results/tuning_compare_splits.csv,
results/tuning_summary.csv. Run: python scripts/03_tuning.py [n_trials]"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from src.data import ROOT, load_uci
from src.models import phishnet
from src.stats import corrected_ttest

N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
optuna.logging.set_verbosity(optuna.logging.WARNING)
X, y, easy, hard = load_uci()                          # PhishNet dataset (UCI), duplicates removed
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)  # tuning uses Xtr only


def params_from(trial):
    p = {"gb_n": trial.suggest_int("gb_n", 50, 300, step=25),
         "gb_lr": trial.suggest_float("gb_lr", 0.02, 0.3, log=True),
         "gb_depth": trial.suggest_int("gb_depth", 2, 6),
         "use_knn": trial.suggest_categorical("use_knn", [True, False]),
         "dt_depth": trial.suggest_int("dt_depth", 3, 30),
         "C": trial.suggest_float("C", 1e-3, 10, log=True)}
    p["knn_k"] = trial.suggest_int("knn_k", 3, 25) if p["use_knn"] else 5
    return p


def objective(trial):
    p = params_from(trial)
    accs, times = [], []
    for f, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(Xtr, ytr)):
        Xa, ya = RandomOverSampler(random_state=0).fit_resample(Xtr.iloc[a], ytr[a])
        m = phishnet(0, cv=3, **p).fit(Xa, ya)
        t0 = time.time(); pr = m.predict(Xtr.iloc[b]); times.append((time.time() - t0) / len(b) * 1e6)
        accs.append((pr == ytr[b]).mean() * 100)
    return float(np.mean(accs)), float(np.mean(times))   # accuracy %, prediction ms per 1000 sites


study = optuna.create_study(directions=["maximize", "minimize"], sampler=optuna.samplers.NSGAIISampler(seed=0))
study.enqueue_trial({"gb_n": 100, "gb_lr": 0.1, "gb_depth": 3, "use_knn": True, "dt_depth": 30, "C": 0.0337, "knn_k": 5})
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
trials = study.trials_dataframe()
trials.to_csv(ROOT / "results" / "tuning_trials.csv", index=False)
pareto = pd.DataFrame([{"trial": t.number, "cv_accuracy_%": t.values[0], "predict_ms_per_1000_sites": t.values[1], **t.params}
                       for t in study.best_trials]).sort_values("cv_accuracy_%", ascending=False)
pareto.to_csv(ROOT / "results" / "tuning_pareto.csv", index=False)
print(pareto.to_string())

paper_cv_acc = study.trials[0].values[0]        # trial 0 = PhishNet's own settings


def to_params(row):
    p = {k: row[k] for k in ["gb_n", "gb_lr", "gb_depth", "use_knn", "dt_depth", "C"]}
    p = {"gb_n": int(p["gb_n"]), "gb_lr": float(p["gb_lr"]), "gb_depth": int(p["gb_depth"]),
         "use_knn": bool(p["use_knn"]), "dt_depth": int(p["dt_depth"]), "C": float(p["C"])}
    p["knn_k"] = int(row["knn_k"]) if p["use_knn"] and not pd.isna(row.get("knn_k")) else 5
    return p


# Two picks from the Pareto front: the most accurate one, and the fastest one that is at least as accurate
# as PhishNet's settings in cross-validation.
most_acc = to_params(pareto.iloc[0])
ok = pareto[pareto["cv_accuracy_%"] >= paper_cv_acc].sort_values("predict_ms_per_1000_sites")
fastest = to_params(ok.iloc[0]) if len(ok) else most_acc
(ROOT / "results" / "tuned_params.json").write_text(json.dumps(
    {"paper_cv_accuracy_%": paper_cv_acc, "most_accurate": most_acc, "fastest_as_accurate": fastest}, indent=2))
print("most accurate:", most_acc, "\nfastest as accurate:", fastest)
CANDIDATES = [("PhishNet (paper settings)", {}), ("Tuned: most accurate", most_acc), ("Tuned: fastest as accurate", fastest)]

rows = []
for seed in range(10):
    a, b, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=100 + seed)  # fresh splits
    Xa, yA = RandomOverSampler(random_state=seed).fit_resample(a, ya)
    for name, kw in CANDIDATES:
        t0 = time.time(); m = phishnet(seed, **kw).fit(Xa, yA); tt = time.time() - t0
        t0 = time.time(); pr = m.predict(b); tp = (time.time() - t0) / len(b) * 1e6
        rows.append({"seed": seed, "model": name, "accuracy_%": (pr == yb).mean() * 100,
                     "f1_phishing_%": f1_score(yb, pr) * 100, "train_s": tt, "predict_ms_per_1000_sites": tp})
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(ROOT / "results" / "tuning_compare_splits.csv", index=False)
summ = cmp_.groupby("model", sort=False).mean(numeric_only=True).drop(columns="seed").round(3)
base = cmp_[cmp_.model == CANDIDATES[0][0]].sort_values("seed")
for name, _ in CANDIDATES[1:]:
    tuned = cmp_[cmp_.model == name].sort_values("seed")
    for col in ["accuracy_%", "f1_phishing_%", "train_s", "predict_ms_per_1000_sites"]:
        diff, p = corrected_ttest(tuned[col].values, base[col].values)
        summ.loc[f"{name}: difference vs paper", col] = round(diff, 3)
        summ.loc[f"{name}: p-value (corrected paired t-test)", col] = round(p, 4)
summ.to_csv(ROOT / "results" / "tuning_summary.csv")
print(summ.to_string())
