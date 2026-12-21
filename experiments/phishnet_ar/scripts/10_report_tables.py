"""Every table of the final report, rebuilt from the result files of a run.

Reads results/ (Weeks 1-7 scripts) and experiments/phishnet_ar/results/ (scripts 01-08) and writes one CSV per report
table to experiments/phishnet_ar/results/report_tables/. Numbers are kept as numbers (mean and std in separate
columns) so that two runs can be compared cell by cell.

Run:
  python scripts/10_report_tables.py                      # tables from this repository's results
  python scripts/10_report_tables.py --compare OTHER_ROOT  # also compare with another copy of the results
                                                           # (OTHER_ROOT holds results/ and experiments/phishnet_ar/results/)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from src.stats import corrected_ttest  # noqa: E402

REPO = HERE.parents[1]
OUT = HERE / "results" / "report_tables"
M5 = ["PhishNet 1.0", "Hard features only", "Stack by trust only", "Attack-aware training only", "LEPD model"]
U, P = "PhishNet dataset (UCI)", "PhiUSIIL (larger dataset)"
PN, AR = "PhishNet", "PhishNet-AR (stack by trust + attack-aware)"
T0, TA, TF = "PhishNet (paper settings)", "Tuned: most accurate", "Tuned: fastest as accurate"
# columns that measure time or file size depend on the machine, not on the method
MACHINE = re.compile(r"(train_s|_ms|ms_|mean_ms|model_file_MB|times faster)", re.I)


def build(root: Path) -> dict:
    res, exp = root / "results", root / "experiments" / "phishnet_ar" / "results"
    rd = lambda p, **k: pd.read_csv(p, **k)   # noqa: E731
    T = {}

    fair = rd(exp / "fair_testing.csv")
    T["section3_2_data_audit"] = fair[["check", "value"]]

    bp = rd(res / "week5_base_paper_summary.csv").set_index("model")
    att = rd(exp / "attack_test_summary.csv").set_index(["dataset", "model"])
    tun = rd(exp / "tuning_summary.csv").set_index("model")
    g6 = rd(res / "week6_lepd_guard_summary.csv").set_index(["test_set", "model"])
    T["table04_protocols"] = pd.DataFrame({
        "protocol": ["P0 Paper setting", "P1 Clean rows", "P2 Attack test", "P3 Tuning test", "P4 Guard test"],
        "phishnet_accuracy_%": [bp.loc["PhishNet 1.0 (Optuna stacking)", "ours_all_accuracy_%"],
                                bp.loc["PhishNet 1.0 (Optuna stacking)", "ours_clean_accuracy_%"],
                                att.loc[(U, PN), "accuracy_%"], tun.loc[T0, "accuracy_%"],
                                g6.loc[("normal test websites", "PhishNet-Guard"), "phishnet_accuracy_%"]]})

    T["table07_base_paper"] = bp.reset_index()[["model", "paper_accuracy_%", "paper_f1_%", "ours_all_accuracy_%",
                                                "ours_all_accuracy_sd", "ours_all_f1_%", "ours_clean_accuracy_%",
                                                "ours_clean_accuracy_sd", "ours_clean_f1_%"]]
    T["section1_3_grouped_vs_ordinary_cv"] = rd(res / "week5_base_paper_cv_summary.csv")

    gcv = rd(exp / "grouped_cv_summary.csv")
    T["table08_grouped_cv"] = gcv[["model", "accuracy_% (mean) ordinary 5-fold", "accuracy_% (mean) grouped 5-fold",
                                   "accuracy drop (points)"]]

    ext = rd(exp / "extended_summary.csv")
    keep = ["accuracy_%", "precision_%", "recall_%", "f1_%", "false_alarm_%", "roc_auc_clean", "roc_auc_full_disguise",
            "caught_partial_%", "caught_full_%"]
    T["table09_tableB1_all_metrics"] = ext[["dataset", "model"] + [c for k in keep for c in (k, k + "_std")]]
    T["table10_matched_false_alarms"] = ext[["dataset", "model", "caught_full_%", "false_alarm_%",
                                             "caught_full_at_fa1_%", "caught_full_at_fa5_%"]]
    e = ext.set_index(["dataset", "model"])
    T["table11_ablation"] = pd.DataFrame([{"model": m, **{f"{d} {k}": e.loc[(d, m), k] for d in ("UCI", "PhiUSIIL")
                                                          for k in ("accuracy_%", "false_alarm_%", "caught_full_%")}}
                                          for m in M5])
    T["table12_split_sensitivity"] = rd(exp / "split_sensitivity_summary.csv")[
        ["split", "model", "accuracy_% (mean)", "false_alarm_% (mean)", "caught_full_disguise_% (mean)"]]

    gr = rd(exp / "extended_greedy_splits.csv")
    gm = gr.groupby(["dataset", "model"])["caught_greedy_%"].mean()
    t13 = ext[["dataset", "model", "caught_full_other_donors_%", "caught_full_plus_1_hard_%", "caught_full_plus_2_hard_%"]].copy()
    t13["caught_greedy_%"] = [gm.get((d, m), np.nan) for d, m in zip(t13.dataset, t13.model)]
    T["table13_unseen_attacks"] = t13

    T["table14_check_first_by_alpha"] = rd(res / "week7_check_first_workload_summary.csv")

    team = rd(HERE / "results_team_first_run" / "tuning_summary.csv").set_index("model")
    T["table15_tuning_and_cost"] = pd.DataFrame(
        [{"model": n, "accuracy_%": tun.loc[n, "accuracy_%"], "f1_%": tun.loc[n, "f1_phishing_%"],
          "train_s": tun.loc[n, "train_s"], "predict_ms_per_1000_sites": tun.loc[n, "predict_ms_per_1000_sites"],
          "predict_ms_per_1000_sites (first Linux run)": team.loc[n, "predict_ms_per_1000_sites"]} for n in (T0, TA, TF)]
        + [{"model": lab, "accuracy_%": e.loc[("UCI", mm), "accuracy_%"], "train_s": att.loc[(U, ma), "train_s"],
            "predict_ms_per_1000_sites": att.loc[(U, ma), "predict_ms_per_1000_sites"]}
           for lab, mm, ma in (("PhishNet 1.0 (P2, UCI)", "PhishNet 1.0", PN), ("LEPD model (P2, UCI)", "LEPD model", AR))])
    T["section6_7_tuning_p_values"] = tun.reset_index()[tun.reset_index().model.str.contains("p-value|difference")]

    spl = rd(exp / "extended_splits.csv")

    def tt(d, a, b, k, frame=spl):
        x = frame[(frame.dataset == d) & (frame.model == a)].sort_values("seed")[k].values
        y = frame[(frame.dataset == d) & (frame.model == b)].sort_values("seed")[k].values
        return corrected_ttest(x, y)

    rows = []
    for d in ("UCI", "PhiUSIIL"):
        for b in ("PhishNet 1.0", "Hard features only", "Stack by trust only", "Attack-aware training only"):
            for k in ("accuracy_%", "false_alarm_%", "caught_full_%", "caught_full_at_fa1_%", "caught_full_at_fa5_%",
                      "caught_full_other_donors_%", "caught_full_plus_2_hard_%"):
                dlt, p = tt(d, "LEPD model", b, k)
                rows.append({"dataset": d, "comparison": f"LEPD minus {b}", "measure": k, "mean_difference": dlt, "p_value": p})
            if b in set(gr.model):
                dlt, p = tt(d, "LEPD model", b, "caught_greedy_%", gr)
                rows.append({"dataset": d, "comparison": f"LEPD minus {b}", "measure": "caught_greedy_%",
                             "mean_difference": dlt, "p_value": p})
    T["tableB2_t_tests"] = pd.DataFrame(rows)
    T["section6_4_attack_test_significance"] = rd(exp / "attack_test_significance.csv")
    T["abstract_attack_test_summary"] = rd(exp / "attack_test_summary.csv")

    T["figure6_shap_easy_view"] = rd(exp / "shap_easy_view.csv").head(10)
    T["figure6_shap_hard_view"] = rd(exp / "shap_hard_view.csv")
    T["section6_8_meta_coefficients"] = rd(exp / "meta_coefficients.csv")
    T["section6_8_worked_case"] = rd(exp / "worked_cases.csv")

    scen = rd(res / "week3_hotel_scenarios.csv")
    look = rd(res / "week5_lookalike_summary_after.csv").set_index("set")
    speed = rd(res / "week5_speed.csv").set_index("operation")
    seed0 = rd(res / "week6_lepd_guard_seed0.csv").set_index("test_set")
    wl = rd(res / "week7_check_first_workload_summary.csv").set_index(["model", "alpha"])
    rep = (res / "week6_pytest_report.txt").read_text(encoding="utf8", errors="replace")
    tests = re.search(r"(\d+) passed", rep)
    cov = re.search(r"TOTAL\s+\d+\s+\d+\s+(\d+)%", rep)
    T["table16_requirements_and_section7_4"] = pd.DataFrame([
        ("P1 hotel scenarios correct", int(scen["correct"].astype(str).eq("True").sum()), len(scen)),
        ("P1 generated look-alike attacks correct", look.loc["attack", "correct"], look.loc["attack", "cases"]),
        ("P1 normal sites with no alarm", look.loc["normal", "correct"], look.loc["normal", "cases"]),
        ("P2 LEPD-Guard phishing shown SAFE at alpha 1% (clean) %", wl.loc[("LEPD-Guard", 0.01), "phishing_shown_safe_%"], np.nan),
        ("P2 LEPD-Guard disguised phishing shown SAFE at alpha 1% %", wl.loc[("LEPD-Guard", 0.01), "disguised_phishing_shown_safe_%"], np.nan),
        ("P7 link check + verdict ms", speed.loc["link check + verdict (Check A)", "mean_ms"], np.nan),
        ("P7 LEPD model file MB", seed0.loc["normal test websites", "model_file_MB"], np.nan),
        ("P9 PhiUSIIL LEPD minus PhishNet caught full (points)", tt("PhiUSIIL", "LEPD model", "PhishNet 1.0", "caught_full_%")[0], np.nan),
        ("P9 UCI LEPD minus PhishNet caught full (points)", tt("UCI", "LEPD model", "PhishNet 1.0", "caught_full_%")[0], np.nan),
        ("7.4 automated tests passed", int(tests.group(1)) if tests else np.nan, np.nan),
        ("7.4 line coverage %", int(cov.group(1)) if cov else np.nan, np.nan),
    ], columns=["item", "value", "out_of"])
    return T


def keys_of(df):
    return [c for c in df.columns if c in ("alpha", "p") or not pd.api.types.is_numeric_dtype(df[c])]


def compare(new: dict, old: dict) -> pd.DataFrame:
    """Cell-by-cell difference of two runs. Returns one row per table."""
    out = []
    for name, a in new.items():
        b = old.get(name)
        if b is None:
            out.append({"table": name, "cells_compared": 0, "largest_difference": np.nan, "where": "not in the other run"})
            continue
        k = keys_of(a)
        if k:
            m = a.merge(b, on=k, how="outer", suffixes=("", " (other)"), indicator=True)
        else:
            m = a.join(b.add_suffix(" (other)"))
        num = [c for c in a.columns if c not in k and not MACHINE.search(c) and c + " (other)" in m.columns]
        diffs = []
        for c in num:
            d = (pd.to_numeric(m[c], errors="coerce") - pd.to_numeric(m[c + " (other)"], errors="coerce")).abs()
            for i, v in d.items():
                label = " | ".join(str(m.loc[i, x]) for x in k) if k else str(i)
                if pd.notna(v) and not MACHINE.search(label):   # e.g. the "P7 ... ms" row of Table 16
                    diffs.append((v, f"{label} | {c}"))
        only = int((m["_merge"] != "both").sum()) if "_merge" in m else 0
        big = max(diffs) if diffs else (np.nan, "")
        out.append({"table": name, "cells_compared": len(diffs), "largest_difference": round(big[0], 3) if diffs else np.nan,
                    "where": big[1], "rows_only_in_one_run": only})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", type=Path, help="another copy of the results to compare with")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    new = build(REPO)
    for name, df in new.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n==== {name} ====")
        print(df.round(3).to_string(index=False))
    if a.compare:
        old = build(a.compare)
        c = compare(new, old)
        c.to_csv(OUT / "comparison_with_other_run.csv", index=False)
        print("\n==== this run against", a.compare, "====")
        print("(time, speed and file-size columns are left out: they depend on the machine)")
        print(c.to_string(index=False))


if __name__ == "__main__":
    main()
