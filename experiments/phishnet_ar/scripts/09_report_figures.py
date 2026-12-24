"""Create the feedback figures using this run's results only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import auc

E = Path(__file__).resolve().parents[1] / "results"
R = E.parents[2] / "results"
F = E / "figures"
F.mkdir(exist_ok=True)
models = ["PhishNet 1.0", "Hard features only", "Stack by trust only", "Attack-aware training only", "LEPD model"]
short = ["PhishNet", "Hard features", "Two views", "Augmentation", "LEPD"]
colors = ["#475975", "#ad590c", "#8558a8", "#2166c3", "#007260"]
labels = {"UCI":"UCI  ·  5,849 rows", "PhiUSIIL":"PhiUSIIL  ·  10,000 per split"}
ink = "#152c43"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
  "axes.spines.right":False, "axes.grid":True,"grid.color":"#e3eaef","axes.axisbelow":True,
  "axes.labelcolor":ink, "axes.edgecolor":"#cdd9df","text.color":ink,
  "axes.titleweight":"bold", "xtick.color":ink, "ytick.color":ink, "axes.titlepad":10})

def draw(fig, name, title, line, *, legend=False):
    fig.suptitle(title, x=.055,y=.983,ha="left",weight="bold",fontsize=17)
    fig.text(.055,.923 if fig.get_figheight()<7 else .947,line,fontsize=9.7,color="#426077",va="top")
    if legend:
        h,l = fig.axes[0].get_legend_handles_labels()
        fig.legend(h,l,loc="lower center",bbox_to_anchor=(.5,0),frameon=False,ncol=5,fontsize=9)
    fig.tight_layout(rect=(.025,.07 if legend else .01,.99,.875 if fig.get_figheight()<7 else .90),pad=1.35)
    fig.savefig(F / (name+".png"), dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print(name,flush=True)

roc=pd.read_csv(E/"extended_roc_seed0.csv")
fig,axes=plt.subplots(2,2,figsize=(12,9.6))
for i,(ds,desc) in enumerate(labels.items()):
    for j,test in enumerate(("clean","full disguise")):
        ax=axes[i,j]
        for model,label,col in zip(models,short,colors):
            v=roc[(roc.dataset==ds)&(roc.model==model)&(roc.test_set==test)]
            v_auc=auc(v.fpr,v.tpr)
            ax.plot(v.fpr,v.tpr,lw=2.25 if model==models[-1] else 1.55,
                    color=col,label=f"{label}  {v_auc:.3f}")
        ax.plot([0,1],[0,1],"--",color="#9fb0bd",lw=1)
        ax.set(title=f"{ds}  ·  {test}",xlim=(-.015,1.01),ylim=(-.01,1.035),xlabel="False positive rate",ylabel="True positive rate")
        ax.legend(loc="lower right",frameon=True,facecolor="white",edgecolor="none",fontsize=9)
draw(fig,"fig_roc","Detection across decision thresholds",
     "Each curve and its AUC use the same held-out split (seed 0). The metrics table gives means and SDs across all splits.")

def matrices(suffix,title,filename):
    counts=pd.read_csv(E/("extended_confusion"+suffix+"_total.csv"))
    cmap=LinearSegmentedColormap.from_list("deep",["#edf6f6","#2a8d8d","#07334a"])
    fig,axs=plt.subplots(2,5,figsize=(15,6.5))
    for i,ds in enumerate(labels):
        for j,(label,model) in enumerate(zip(short,models)):
            ax=axs[i,j]
            rec=counts[(counts.dataset==ds)&(counts.model==model)].iloc[0]
            m=np.array([[rec.TN,rec.FP],[rec.FN,rec.TP]],dtype=int)
            frac=m/m.sum(1,keepdims=True)
            ax.grid(False)
            ax.imshow(frac,vmin=0,vmax=1,cmap=cmap)
            for x in range(2):
                for y in range(2):
                    ax.text(x,y,f"{m[y,x]:,}\n{frac[y,x]:.1%}",va="center",ha="center",
                       fontsize=11,color="white" if frac[y,x]>.50 else ink,weight="bold")
            ax.set_xticks([0,1],["Legit.","Phishing"],fontsize=9)
            ax.set_yticks([0,1],["Legit.","Phishing"] if j==0 else ["",""],fontsize=9)
            ax.tick_params(length=0)
            if j==0: ax.set_ylabel(ds,weight="bold")
            if i==0: ax.set_title(label,fontsize=11)
            if i==1: ax.set_xlabel("Predicted",fontsize=9)
    draw(fig,filename,title,"Rows show true labels. Columns show predictions at 0.5. Counts sum over repeated splits, so a site may appear more than once. Percentages are within each row.")

matrices("", "Confusion matrices for unmodified sites", "fig_confusion")
matrices("_disguised", "Confusion matrices under full disguise", "fig_confusion_disguised")

strength=pd.read_csv(E/"extended_strength_summary.csv")
fig,axes=plt.subplots(1,2,figsize=(12,5.3),sharey=True)
for ax,(ds,desc) in zip(axes,labels.items()):
    for model,label,col,marker in zip(models,short,colors,"osD^P"):
        v=strength[(strength.dataset==ds)&(strength.model==model)].sort_values("p")
        ax.plot(100*v.p,v["caught_%"],color=col,label=label,marker=marker,lw=2.1,ms=5)
    ax.set(title=desc,xlabel="Probability of copying each easy feature (%)",xticks=[0,25,50,75,100],ylim=(-2,104))
axes[0].set_ylabel("Phishing detected (%)")
draw(fig,"fig_strength","Detection as the disguise becomes stronger",
    "Mean detection at the 0.5 cutoff. Both datasets use the same five feature-copy probabilities.",legend=True)

split=pd.read_csv(E/"extended_splits.csv")
fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
for ax,(ds,desc) in zip(axes,labels.items()):
    groups=[split.loc[(split.dataset==ds)&(split.model==m),"caught_full_%"].values for m in models]
    box=ax.boxplot(groups,widths=.57,patch_artist=True,medianprops={"color":ink,"lw":2},showfliers=False)
    for j,(b,vals,color) in enumerate(zip(box["boxes"],groups,colors),1):
        b.set(facecolor=color,alpha=.35)
        ax.scatter(np.linspace(j-.16,j+.16,len(vals)),vals,s=16,color=color,zorder=4)
    ax.set_title(f"{ds}  ·  {len(groups[0])} splits")
    ax.set_xticks(range(1,6),["PhishNet","Hard\nfeatures","Two\nviews","Augmen-\ntation","LEPD"],fontsize=9)
    ax.set_ylim(-3,104)
axes[0].set_ylabel("Fully disguised phishing detected (%)")
draw(fig,"fig_box","Variation across test splits","Each point is one split. Boxes span the middle 50% and the central line marks the median.")

fig,axes=plt.subplots(1,2,figsize=(12,5.2),sharey=True)
for ax,(ds,desc) in zip(axes,labels.items()):
    q=split[split.dataset==ds].groupby("model").mean(numeric_only=True).loc[models]
    for i,(metric,tint,tag) in enumerate([("caught_full_at_fa1_%","#007566","1% target"),("caught_full_at_fa5_%","#385eaa","5% target")]):
        y=np.arange(5)+(.2 if i else -.2)
        b=ax.barh(y,q[metric],height=.34,color=tint,label=tag)
        ax.bar_label(b,fmt="%.1f",fontsize=8,padding=3)
    ax.set(title=ds,xlim=(0,114),xlabel="Fully disguised phishing detected (%)")
    ax.set_yticks(np.arange(5),short,fontsize=9)
    ax.set_xticks([0,25,50,75,100])
axes[0].invert_yaxis()
draw(fig,"fig_matched","Comparison at matched false-alarm targets",
    "These are retrospective ROC operating points. The results table also reports the false-alarm rates actually achieved.",legend=True)

tr=pd.read_csv(E/"tuning_trials.csv")
front=pd.read_csv(E/"tuning_pareto.csv").sort_values("predict_ms_per_1000_sites")
fig,ax=plt.subplots(figsize=(9,5))
ax.scatter(tr.values_1,tr.values_0,color="#9fb4c3",label="Completed trial")
ax.plot(front.predict_ms_per_1000_sites,front["cv_accuracy_%"],color=colors[-1],marker="o",label="Pareto front")
ref=json.loads((E/"tuned_params.json").read_text())["reference_cv"]
ax.scatter(ref[1],ref[0],s=70,marker="D",color="#a6400d",label="Fixed reference")
ax.set(xscale="log",xlabel="Prediction time per 1,000 sites (ms, log scale)",ylabel="Three-fold accuracy (%)")
ax.legend(frameon=True,facecolor="white",edgecolor="none")
draw(fig,"fig_pareto","Tuning accuracy and prediction time",f"{len(tr)} trials across 5 generations. Each point uses development folds only. Timings vary by machine.")

fig,axes=plt.subplots(1,2,figsize=(12,5.8))
for ax,view,title,col in zip(axes,["easy","hard"],["Easy view  ·  leading 10","Hard view  ·  all 9"],[colors[-2],colors[-1]]):
    z=pd.read_csv(E/f"shap_{view}_view.csv").head(10).iloc[::-1]
    ax.barh(z.feature,z.mean_abs_shap,color=col,height=.63)
    ax.set(title=title,xlabel="Mean absolute SHAP contribution")
    ax.tick_params(axis="y",labelsize=8.5)
    ax.grid(axis="y",visible=False)
draw(fig,"fig_shap","Which features influenced each view?",
    "Permutation SHAP on 300 held-out UCI rows. Larger magnitudes indicate more influence, independent of direction.")

w=pd.read_csv(R/"week7_check_first_workload_summary.csv")
fig,axes=plt.subplots(1,3,figsize=(13,5.2))
for ax,field,title in zip(axes,["legit_sent_to_check_first_%","phishing_shown_safe_%","disguised_phishing_shown_safe_%"],
                         ["Legitimate sites deferred","Clean phishing shown SAFE","Disguised phishing shown SAFE"]):
    for key,color in [("PhishNet-Guard",colors[0]), ("LEPD-Guard",colors[-1])]:
        z=w[w.model==key].sort_values("alpha")
        b=ax.plot(z.alpha*100,z[field],marker="o",color=color,label=key,linewidth=2.3)
    ax.set_title(title,fontsize=10)
    ax.set(xticks=[1,2,5],xlabel="Calibration level (%)",ylabel="Share of cases (%)")
    ax.set_ylim(bottom=0)
draw(fig,"fig_guard","Safety and staff workload",
    "Five splits of 5,721 conflict-free UCI rows. Each panel has its own vertical scale. Disguise can invalidate the calibration assumption.",legend=True)
