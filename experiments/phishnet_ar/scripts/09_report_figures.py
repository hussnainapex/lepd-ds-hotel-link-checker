"""Figures of the final report (Figures 1 to 6 and B1), drawn from the result CSVs of scripts 03, 06 and 08.
Run: python scripts/09_report_figures.py  ->  results/figures/*.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

EXP = Path(__file__).resolve().parents[1] / "results"
FIG = EXP / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 220, "savefig.bbox": "tight"})
MODELS = ["PhishNet 1.0", "Hard features only", "Stack by trust only", "Attack-aware training only", "LEPD model"]
COL = {"PhishNet 1.0": "#6B7280", "Hard features only": "#D97706", "Stack by trust only": "#7C3AED",
       "Attack-aware training only": "#2563EB", "LEPD model": "#0F766E"}
DS = {"UCI": "UCI (clean rows)", "PhiUSIIL": "PhiUSIIL (10,000-row samples)"}


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("saved", name)


# ---- ROC curves, clean and fully disguised ----
roc = pd.read_csv(EXP / "extended_roc_seed0.csv")
summ = pd.read_csv(EXP / "extended_summary.csv")
fig, axs = plt.subplots(2, 2, figsize=(9, 8))
for i, d in enumerate(DS):
    for j, ts in enumerate(("clean", "full disguise")):
        ax = axs[i, j]
        for m in MODELS:
            r = roc[(roc.dataset == d) & (roc.model == m) & (roc.test_set == ts)]
            if r.empty:
                continue
            k = "roc_auc_clean" if ts == "clean" else "roc_auc_full_disguise"
            auc = summ[(summ.dataset == d) & (summ.model == m)][k].iloc[0]
            ax.plot(r.fpr, r.tpr, color=COL[m], lw=2 if m == "LEPD model" else 1.4, label=f"{m} (AUC {auc:.2f})")
        ax.plot([0, 1], [0, 1], color="#9CA3AF", lw=0.8, ls="--")
        ax.set_title(f"{DS[d]}: {'clean test set' if ts == 'clean' else 'phishing fully disguised'}", fontsize=10)
        ax.set_xlabel("False-alarm rate (legitimate flagged)"); ax.set_ylabel("Detection rate (phishing caught)")
        ax.legend(fontsize=7.5, loc="lower right", frameon=False)
fig.tight_layout()
save(fig, "fig_roc.png")

# ---- detection vs disguise strength ----
st = pd.read_csv(EXP / "extended_strength_summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, d in zip(axs, DS):
    for m in MODELS:
        r = st[(st.dataset == d) & (st.model == m)]
        ax.plot(r.p * 100, r["caught_%"], marker="o", ms=4, color=COL[m], lw=2 if m == "LEPD model" else 1.4, label=m)
    ax.set_title(DS[d], fontsize=10); ax.set_xlabel("Share of easy-to-fake signs copied from a legitimate site (%)")
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(0, 102)
axs[0].set_ylabel("Phishing caught (%)")
axs[1].legend(fontsize=7.5, frameon=False, loc="lower left")
fig.tight_layout()
save(fig, "fig_strength.png")

# ---- confusion matrices (summed over splits, clean test set) ----
cm = pd.read_csv(EXP / "extended_confusion_total.csv")
show = ["PhishNet 1.0", "Attack-aware training only", "LEPD model"]
fig, axs = plt.subplots(2, 3, figsize=(9, 6))
for i, d in enumerate(DS):
    for j, m in enumerate(show):
        r = cm[(cm.dataset == d) & (cm.model == m)].iloc[0]
        M = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ax = axs[i, j]; ax.grid(False)
        ax.imshow(M / M.sum(1, keepdims=True), cmap="Greens", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                v = M[a, b] / M[a].sum() * 100
                ax.text(b, a, f"{M[a, b]:,}\n({v:.1f}%)", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 60 else "#111827")
        ax.set_xticks([0, 1], ["legitimate", "phishing"]); ax.set_yticks([0, 1], ["legitimate", "phishing"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual" if j == 0 else "")
        ax.set_title(f"{d}: {m}", fontsize=9)
fig.tight_layout()
save(fig, "fig_confusion.png")

# ---- box plots across splits ----
sp = pd.read_csv(EXP / "extended_splits.csv")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, d in zip(axs, DS):
    data = [sp[(sp.dataset == d) & (sp.model == m)]["caught_full_%"].values for m in MODELS]
    b = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "#111827"})
    for patch, m in zip(b["boxes"], MODELS):
        patch.set_facecolor(COL[m]); patch.set_alpha(0.75)
    ax.set_xticks(range(1, 6), ["PhishNet", "Hard\nonly", "Stack by\ntrust only", "Attack-aware\nonly", "LEPD"], fontsize=8)
    ax.set_title(f"{DS[d]}: {len(data[0])} splits", fontsize=10)
axs[0].set_ylabel("Fully disguised phishing caught (%)")
fig.tight_layout()
save(fig, "fig_boxplots.png")

# ---- tuning Pareto front ----
tr = pd.read_csv(EXP / "tuning_trials.csv")
tr = tr[tr.state == "COMPLETE"]
par = pd.read_csv(EXP / "tuning_pareto.csv")
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.scatter(tr.values_1, tr.values_0, s=18, color="#9CA3AF", label="Trial")
ps = par.sort_values("predict_ms_per_1000_sites")
ax.plot(ps.predict_ms_per_1000_sites, ps["cv_accuracy_%"], marker="o", ms=5, color="#0F766E", lw=1.6, label="Pareto front")
t0 = tr[tr.number == 0].iloc[0]
ax.scatter([t0.values_1], [t0.values_0], s=60, marker="D", color="#B91C1C", label="Trial 0: PhishNet settings", zorder=5)
ax.set_xscale("log"); ax.set_xlabel("Prediction time (ms per 1,000 sites, log scale)"); ax.set_ylabel("Cross-validated accuracy (%)")
ax.legend(fontsize=8, frameon=False)
save(fig, "fig_pareto.png")

# ---- SHAP per view ----
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, v, t in zip(axs, ("easy", "hard"), ("Easy-to-fake view (top 10)", "Hard-to-fake view (all 9)")):
    s = pd.read_csv(EXP / f"shap_{v}_view.csv").head(10).iloc[::-1]
    ax.barh(s.feature, s.mean_abs_shap, color="#2563EB" if v == "easy" else "#0F766E", height=0.6)
    ax.set_title(t, fontsize=10); ax.set_xlabel("Mean |SHAP value| (phishing score)"); ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig_shap.png")

# ---- methodology flowchart ----
fig, ax = plt.subplots(figsize=(9, 5.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 62)


def box(x, y, w, h, text, fc="#F3F4F6", ec="#374151", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.3, weight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "-|>", "color": "#374151", "lw": 1})


box(2, 52, 20, 7, "UCI and PhiUSIIL\ndatasets", bold=True)
box(27, 52, 22, 7, "Data audit: duplicates,\nconflicts, label direction, leak")
box(54, 52, 20, 7, "Split by controllability:\neasy (E) / hard (H) signs")
box(79, 52, 19, 7, "Train / calibration /\ntest split")
arrow(22, 55.5, 27, 55.5); arrow(49, 55.5, 54, 55.5); arrow(74, 55.5, 79, 55.5)
box(2, 36, 30, 9, "Attack-aware training:\n2 disguised copies of every row\n(both classes, each E sign p = 0.5)", fc="#DBEAFE")
box(37, 40, 24, 6, "Easy view: PhishNet stack\non E signs -> score pE", fc="#DBEAFE")
box(37, 31, 24, 6, "Hard view: PhishNet stack\non H signs -> score pH", fc="#D1FAE5")
box(66, 35, 32, 8, "Meta logistic regression on\nlogit(pE), logit(pH), logit(pE) x logit(pH)\n(out-of-fold scores)", fc="#E0E7FF")
arrow(88, 52, 88, 47.5); arrow(88, 47.5, 17, 47.5); arrow(17, 47.5, 17, 45.4)
arrow(32, 41, 37, 43); arrow(32, 39, 37, 34); arrow(61, 43, 66, 40); arrow(61, 34, 66, 37)
box(2, 16, 30, 9, "Optional: NSGA-II whole-model tuning\n(accuracy and prediction time)", fc="#FEF3C7")
box(37, 16, 26, 9, "Mondrian split-conformal\ncalibration (20% of data)\np-value per class", fc="#FCE7F3")
box(68, 16, 30, 9, "Decision for alpha:\nSAFE / CHECK FIRST / PHISHING\n+ reason from the two views", fc="#FCE7F3", bold=True)
arrow(82, 35, 50, 25.4); arrow(63, 20.5, 68, 20.5); arrow(32, 20.5, 37, 20.5)
box(2, 1, 96, 8, "Evaluation: repeated splits; accuracy, precision, recall, F1, ROC-AUC, false alarms; partial / full disguise, "
                 "strength curve,\nmatched false-alarm rate, unseen attacks (other donors, faked hard signs, greedy); "
                 "SAFE-miss and CHECK FIRST rates; corrected resampled t-test", fc="#FFFFFF")
arrow(83, 16, 83, 9.4)
save(fig, "fig_flowchart.png")
