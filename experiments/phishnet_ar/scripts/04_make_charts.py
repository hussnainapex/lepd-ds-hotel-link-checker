"""Charts for the report. Run after scripts 02 and 03. Writes PNGs into results/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.data import ROOT

R = ROOT / "results"
COLORS = ["#257de0", "#f47230", "#00b894"]       # fixed categorical order: blue, orange, aqua
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

# 1. Attack test: phishing caught, by attack level, model and dataset
s = pd.read_csv(R / "attack_test_summary.csv")
levels = [("phishing_caught_no_attack_%", "No disguise"), ("phishing_caught_partial_attack_%", "Partial disguise"),
          ("phishing_caught_full_attack_%", "Full disguise")]
models = list(dict.fromkeys(s["model"]))
short = {m: m.replace(" (stack by trust + attack-aware)", "") for m in models}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, (dname, g) in zip(axes, s.groupby("dataset", sort=False)):
    x = np.arange(len(levels)); w = 0.26
    for i, m in enumerate(models):
        vals = [g.loc[g.model == m, c].values[0] for c, _ in levels]
        bars = ax.bar(x + (i - 1) * w, vals, w - 0.02, color=COLORS[i], label=short[m], zorder=2)
        ax.text(x[-1] + (i - 1) * w, vals[-1] + 1.5, f"{vals[-1]:.0f}%", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(x, [l for _, l in levels]); ax.set_ylim(0, 108)
    ax.set_title(dname, color=INK, loc="left", fontsize=11)
    ax.yaxis.grid(True, color=GRID, zorder=0)
axes[0].set_ylabel("Phishing sites caught (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(0.99, 0.99))
fig.suptitle("Phishing caught when the phisher disguises the site (average over splits)", x=0.06, y=0.9, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(R / "chart_attack_test.png", dpi=160); plt.close(fig)

# 2. Tuning: all trials, Pareto front, paper settings
t = pd.read_csv(R / "tuning_trials.csv"); p = pd.read_csv(R / "tuning_pareto.csv")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.scatter(t["values_1"], t["values_0"], s=30, color="#b9b9b9", label="Tried settings", zorder=2)
ax.plot(p.sort_values("predict_ms_per_1000_sites")["predict_ms_per_1000_sites"],
        p.sort_values("predict_ms_per_1000_sites")["cv_accuracy_%"], "-o", color=COLORS[0], ms=7, lw=2,
        label="Best trade-offs (Pareto front)", zorder=3)
ax.scatter(t["values_1"].iloc[0], t["values_0"].iloc[0], s=90, color=COLORS[1], marker="D", edgecolor="white",
           label="PhishNet's settings", zorder=4)
ax.set_xlabel("Prediction time (ms per 1,000 sites)"); ax.set_ylabel("Cross-validated accuracy (%)")
ax.yaxis.grid(True, color=GRID, zorder=0); ax.legend(frameon=False, fontsize=9)
ax.set_title("Whole-model tuning on PhishNet dataset (UCI) (duplicates removed)", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(R / "chart_tuning_pareto.png", dpi=160); plt.close(fig)
print("saved charts")
