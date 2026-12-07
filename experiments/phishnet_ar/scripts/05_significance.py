"""Corrected paired t-tests on the attack test results. Writes results/attack_test_significance.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.data import ROOT
from src.stats import corrected_ttest

r = pd.read_csv(ROOT / "results" / "attack_test_splits.csv")
PN, AT, AR = "PhishNet", "PhishNet + attack-aware training", "PhishNet-AR (stack by trust + attack-aware)"
rows = []
for d, g in r.groupby("dataset", sort=False):
    get = lambda m, c: g[g.model == m].sort_values("seed")[c].values
    for a, b in [(AR, PN), (AR, AT), (AT, PN)]:
        for c in ["accuracy_%", "false_alarm_%", "phishing_caught_full_attack_%", "phishing_caught_partial_attack_%"]:
            diff, p = corrected_ttest(get(a, c), get(b, c))
            rows.append({"dataset": d, "comparison": f"{a} minus {b}", "measure": c, "mean_difference": round(diff, 2),
                         "p_value": round(p, 4), "splits": len(get(a, c))})
out = pd.DataFrame(rows); out.to_csv(ROOT / "results" / "attack_test_significance.csv", index=False)
print(out.to_string())
