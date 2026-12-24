"""Rebuild the report evidence from per-split data, not copied averages.

Output paths and table numbers follow the team's Assessment 3 report. Proportions
are in percent except for ROC-AUC, alpha, cutoffs, and p-values.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn.metrics import auc

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OUT = HERE / "results"
T = OUT / "report_tables"
R = REPO / "results"
T.mkdir(exist_ok=True)
PN, HARD, STACK, AT, LEPD = MODELS = ["PhishNet 1.0", "Hard features only",
    "Stack by trust only", "Attack-aware training only", "LEPD model"]
DATA = {"UCI": 10, "PhiUSIIL": 5}
KEY = ["dataset", "model"]
checks = []

def check(label, ok):
    if not ok:
        raise ValueError("Evidence check failed: " + label)
    checks.append(label)

def save(frame, name):
    frame.to_csv(T / (name + ".csv"), index=False, float_format="%.10g")

def read(name, base=OUT):
    return pd.read_csv(base / (name + ".csv"))

def paired_tests(frame, columns, contrasts):
    """Two-sided Nadeau–Bengio correction for repeated 80/20 splits."""
    rows = []
    for dataset, part in frame.groupby("dataset",sort=False):
        for model_a, model_b in contrasts:
            for a, b in columns:
                x = part[part.model == model_a].set_index("seed")[a].sort_index()
                y = part[part.model == model_b].set_index("seed")[b].sort_index()
                if not (x.index.is_unique and x.index.equals(y.index) and len(x) >= 2):
                    raise ValueError("The paired test needs matching, distinct seed IDs.")
                d = x - y
                if not np.isfinite(d).all():
                    raise ValueError("Missing or non-finite paired values")
                n = len(d)
                se = d.std(ddof=1)*np.sqrt(1/n + .2/.8)
                diff = d.mean()
                margin = student.ppf(.975, n-1)*se
                p = 2*student.sf(abs(diff)/se, n-1) if se > 0 else np.nan
                rows.append(dict(dataset=dataset, first=model_a, second=model_b, metric=a,
                    versus_metric=b, pairs=n, mean_difference=diff, corrected_SE=se,
                    lower95=diff-margin, upper95=diff+margin,
                    p_two_sided=p, note="zero variance, p undefined" if not se else ""))
    return pd.DataFrame(rows)

def summaries(rows, cols, keys=KEY):
    g = rows.groupby(keys,sort=False)[cols]
    return pd.concat([g.mean(), g.std(ddof=1).add_suffix("_sd")],axis=1).reset_index()

def verify_cm(s, suffix):
    cm = read("extended_confusion"+suffix+"_splits")
    keys = KEY+["seed"]
    merged = s.merge(cm, on=keys, validate="one_to_one")
    check("Complete confusion rows "+(suffix or "clean"), len(merged)==len(s)==len(cm))
    tp,fp,tn,fn = (merged[c] for c in ("TP","FP","TN","FN"))
    total = tp+fp+tn+fn
    check("Held-out totals "+(suffix or "clean"),
          (total==merged.dataset.map({"UCI":1170,"PhiUSIIL":2000})).all())
    computed = {"accuracy_%": (tp+tn)/total, "precision_%":tp/(tp+fp).clip(lower=1),
                "recall_%":tp/(tp+fn), "f1_%":2*tp/(2*tp+fp+fn),
                "false_alarm_%":fp/(fp+tn)}
    if suffix:
        check("Full-disguise recall agrees with TP / positives",
              np.allclose(100*computed["recall_%"],merged["caught_full_%"]))
    else:
        check("Accuracy, precision, recall, F1 and false alarms match the counts",
              all(np.allclose(100*v,merged[k]) for k,v in computed.items()))
    for k,v in computed.items():
        cm[k] = v.to_numpy()*100
    if suffix:
        save(summaries(cm,list(computed)), "tableB1_disguised")
    counts = cm.groupby(KEY, sort=False)[["TN","FP","FN","TP"]].sum().reset_index()
    save(counts,"figureB1_counts"+(suffix or "_clean"))

def compare(name, fresh, keys, columns):
    original = read("f05e1d0_"+name, REPO/"reference")
    comp = original[keys+columns].merge(fresh[keys+columns],on=keys,how="outer",
        indicator=True,validate="one_to_one",suffixes=("_reference","_run"))
    check("All reference keys present for "+name, (comp["_merge"]=="both").all())
    for col in columns:
        comp[col+"_delta_pp"] = comp[col+"_run"] - comp[col+"_reference"]
    save(comp.drop(columns="_merge"),"compare_"+name)

def build():
    s = read("extended_splits")
    g = read("extended_greedy_splits")
    check("One record per split and model", len(s)==75 and not s.duplicated(KEY+["seed"]).any())
    check("Every score is finite", np.isfinite(s.select_dtypes("number")).all().all())
    check("All rates in range", s.filter(regex=r'_%$').apply(lambda col: col.between(0,100)).all().all())
    check("Both AUCs in range", s.filter(regex=r'^roc_auc').apply(lambda col: col.between(0,1)).all().all())
    for name, n in DATA.items():
        a = s[s.dataset == name]
        check(name+" has five models and the correct paired seeds",
              set(a.model)==set(MODELS) and all(set(x.seed)==set(range(n)) for _,x in a.groupby("model")))
    check("Five models on three adaptive evaluation splits per dataset",
          len(g)==30 and g.groupby(KEY).ngroups==10 and
          all(sorted(x.seed)==[0,1,2] for _,x in g.groupby(KEY)))
    verify_cm(s,"")
    verify_cm(s,"_disguised")
    r = read("extended_roc_seed0")
    check("All twenty seed-zero ROC curves", r.groupby(KEY+["test_set"]).ngroups==20)
    for (ds, model, test), pts in r.groupby(KEY+["test_set"]):
        col = "roc_auc_clean" if test=="clean" else "roc_auc_full_disguise"
        v = s[(s.seed==0)&(s.dataset==ds)&(s.model==model)][col].item()
        if not np.isclose(auc(pts.fpr,pts.tpr), v, atol=1e-8):
            raise ValueError("Mismatch between seed-zero ROC and AUC")
    check("Seed-zero curves match the corresponding AUC values", True)
    metrics = ["accuracy_%","precision_%","recall_%","f1_%","false_alarm_%","roc_auc_clean",
        "roc_auc_full_disguise","caught_partial_%","caught_full_%","false_alarm_on_cloned_legit_%"]
    save(summaries(s,metrics), "table09_B1_metrics")
    save(summaries(s,["accuracy_%","false_alarm_%","caught_full_%"]), "table11_ablation")
    fa = ["caught_full_%","false_alarm_%","caught_full_at_fa1_%","caught_full_at_fa5_%"]
    matched = summaries(s,fa+["realised_fa1_%","realised_fa5_%"])
    save(matched,"table10_matched")
    compare("table10",matched,KEY,fa)
    unseen = ["caught_full_other_donors_%","caught_full_plus_1_hard_%","caught_full_plus_2_hard_%"]
    save(summaries(s,unseen).merge(summaries(g,["caught_greedy_%"]),on=KEY), "table13_unseen")
    pairs = [(LEPD, b) for b in (PN,HARD,STACK,AT)] + [(AT,PN)]
    tests = paired_tests(s,[(c,c) for c in metrics+fa[2:]+unseen],pairs)
    tests = pd.concat([tests,paired_tests(g,[("caught_greedy_%","caught_greedy_%")],pairs),
        paired_tests(s,[("caught_full_%","recall_%")],[(PN,PN)])],ignore_index=True)
    save(tests,"tableB2_corrected_tests")
    save(summaries(s,["train_s","predict_ms_per_1000_sites","model_MB"]), "table15_cost")
    ab = read("week7_check_first_workload_5splits",R)
    check("All guard models, levels and splits", len(ab)==30 and
          set(ab.model)=={"LEPD-Guard","PhishNet-Guard"} and set(ab.alpha)=={.01,.02,.05} and
          all(sorted(x.seed)==list(range(5)) for _,x in ab.groupby(["model","alpha"])))
    measures = [c for c in ab.columns if c.endswith("_%")]
    guard = summaries(ab,measures,["model","alpha"])
    save(guard,"table14_guards")
    compare("table14",guard,["model","alpha"],measures)
    base = read("week5_base_paper_summary",R)
    save(base,"table07_paper")
    grouped = read("grouped_cv_folds")
    check("Ordinary and grouped CV cover all models and folds",
          grouped.model.nunique()==11 and set(MODELS)<=set(grouped.model) and
          grouped.groupby(["model","cv"]).ngroups==22 and
          all(sorted(x.fold)==list(range(5)) for _,x in grouped.groupby(["model","cv"])))
    save(read("grouped_cv_summary"),"table08_grouped")
    split = read("split_sensitivity_splits")
    check("Three feature splits, two models, five seeds", len(split)==30 and
          split.split.nunique()==3 and split.groupby(["split","model"]).seed.nunique().eq(5).all())
    save(read("split_sensitivity_summary"),"table12_sensitivity")
    check("Both views have SHAP results", [len(read("shap_"+k+"_view")) for k in ("easy","hard")]==[21,9])
    check("Feature assignments and reasons", len(read("feature_schema").drop_duplicates(["dataset","feature"]))==79)
    trials = read("tuning_trials")
    check("Forty completed Optuna trials",len(trials)==40 and (trials.state=="COMPLETE").all())
    check("Five complete NSGA-II generations",trials.groupby("generation").size().to_dict()==dict.fromkeys(range(5),8))
    tr=read("tuning_summary")
    partitions=read("strict_partitions")
    dev=partitions[partitions.partition=="development"]
    test=partitions[partitions.partition=="test"]
    check("Strict UCI partition sizes and membership",len(dev)==4576 and len(test)==1145 and partitions.uci_deduplicated_row.nunique()==5721)
    check("Three tuning folds exclude the final test set",set(dev.validation_fold)=={0,1,2} and test.validation_fold.eq(-1).all())
    bor=read("boruta_features")
    check("Train-only Boruta and independent paper subset",len(bor)==30 and bor.confirmed.any() and bor.paper_subset.sum()==24 and bor.training_rows.eq(4576).all() and bor.test_rows_used.eq(0).all())
    pred=read("holdout_predictions")
    check("Scored rows equal reserved IDs",np.array_equal(test.uci_deduplicated_row,pred.uci_deduplicated_row))
    check("All five final accuracies match raw predictions",len(tr)==5 and tr.n.eq(1145).all() and all(
        np.isclose(((pred[r["model"]]>=.5)==pred.phishing).mean()*100,r["accuracy_%"]) for _,r in tr.iterrows()))
    adj=read("holdout_tests")
    check("Three prespecified paired tests have valid adjusted probabilities",len(adj)==3 and adj.holm_p.between(0,1).all() and adj.holm_p.ge(adj.mcnemar_exact_p).all())
    transfer=read("transfer_metrics")
    check("External source held fixed for both models",len(transfer)==4 and transfer.query("cohort=='All binary rows'").n.tolist()==[1250,1250] and transfer.ambiguous_excluded.eq(103).all())
    for filename,scores in [("phi_partitions","phi_full_models"),("phi_bulk_partitions","phi_bulk_models")]:
        part=pd.read_csv(OUT/(filename+".csv.gz"))
        out=read(scores)
        train=part[part.partition=="train"]
        held=part[part.partition=="test"]
        check(filename+" covers all 235795 source rows",len(part)==235795 and part.source_row.is_unique and set(part.partition)<={"train","test","duplicate","conflict"})
        check(filename+" has no hostname or feature groups in common",len(train)>0 and len(held)>0 and set(train.group_id).isdisjoint(held.group_id))
        check(filename+" has five models and complete confusion counts",out.model.nunique()==5 and out.n.eq(len(held)).all() and out[["tn","fp","fn","tp"]].sum(axis=1).eq(len(held)).all())
    check("Original models cover every distinct PhiUSIIL vector",len(train)+len(held)==234651)
    save(tr,"table15_tuning")
    bp = base[base.model.str.startswith("PhishNet")].iloc[0]
    w = read("week6_lepd_guard_5splits",R)
    base_guard = w[(w.model=="PhishNet-Guard")&(w.test_set=="normal test websites")]
    check("Guard accuracy measured on five splits", len(base_guard)==5)
    protocols = pd.DataFrame([
        ("P0","Original UCI",11055,24,"10 x 80/20",bp["ours_all_accuracy_%"]),
        ("P1","Conflict-free UCI",5721,24,"10 x 80/20",bp["ours_clean_accuracy_%"]),
        ("P2","Deduplicated UCI",5849,30,"10 x 80/20",s[(s.dataset=="UCI")&(s.model==PN)]["accuracy_%"].mean()),
        ("P3R","Conflict-free UCI",5721,30,"4,576 development / 1,145 test",tr[tr.model=="Reference"]["accuracy_%"].mean()),
        ("P4","Conflict-free UCI",5721,30,"5 x 60/20/20",base_guard["phishnet_accuracy_%"].mean())
    ], columns=["protocol","sample","rows","features","split","PhishNet_accuracy_%"])
    save(protocols,"table04_protocols")
    save(read("fair_testing"),"section3_audit")
    check("Five strength levels for each model and dataset",len(read("extended_strength_splits"))==375)
    print(f"Passed {len(checks)} evidence checks. All regenerated tables saved in {T.name}.")
    (T / "verification.txt").write_text("\n".join("PASS  "+x for x in checks)+"\n",encoding="utf-8")

if __name__=="__main__":
    build()
