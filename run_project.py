"""Command-line entry point for the feedback update. Only local benchmark records are scored."""
from pathlib import Path
from importlib.metadata import version
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
EXP = "experiments/phishnet_ar"
ER = EXP + "/results/"
S = EXP + "/scripts/"
P = ROOT / ".progress"
BASE = ["data", "checker", "tests"]
FULL = BASE + ["audit","reproduction","safety","models","folds","tuning","external","interpret","report"]
# Each named step has one entry point and an explicit list of required files.
# The list also defines which files may appear in an exported results archive.
def tasks(workers=1):
    def task(name, cmd, *outputs):
        return (name,cmd,list(outputs))
    def lab(name,script,outputs, *args):
        return task(name,[S+script,*args],*(ER+x for x in outputs))
    def app(name,script,outputs,*args):
        return task(name,["scripts/"+script,*args],*("results/"+x for x in outputs))
    return {
    "data":[
        task("datasets",["scripts/get_data.py"]),
        app("profile","profile_data.py",["week1_data_profile.csv","week1_duplicate_leakage.csv","week1_feature_values.csv","data_checksum.txt"])],
    "checker":[
        task("train_lepd",["scripts/train_lepd.py"],"models/lepd_guard.joblib","models/lepd_guard.sha256",
            "results/lepd_test_records.csv","results/lepd_test_records_disguised.csv","results/week6_lepd_guard_seed0.csv"),
        app("scenarios","run_scenarios.py",["week3_hotel_scenarios.csv"]),
        app("link_validation","link_validation.py",["link_validation.csv"]),
        task("case",["scripts/check_site.py","--record","15"]),
        task("case_disguised",["scripts/check_site.py","--link","https://www.booking.com/hotel/partner-login","--record","15","--disguised"])],
    "tests":[
        task("tests",["-m","pytest","-q","--cov=src/lepd","--cov-report=term-missing","--junitxml=results/tests.xml"],"results/tests.xml"),
        task("scan",["-m","bandit","-q","-r","src/lepd","app","-f","json","-o","results/bandit.json"],"results/bandit.json"),
        app("validation","test_evidence.py",["checker_validation.csv"]),
        app("speed","measure_speed.py",["lepd_speed.csv"],"lepd")],
    "audit":[
        lab("audit","01_fair_testing.py",["fair_testing.csv","feature_schema.csv"]),
        task("export_data",["scripts/export_clean.py"],"clean_data/uci_dedup.csv.gz","clean_data/uci_clean.csv.gz","clean_data/phi_features.csv.gz")],
    "reproduction":[
        app("eval5","evaluate.py",["week5_guard_10splits.csv","week5_guard_summary.csv"],"week5"),
        app("paper","base_paper_comparison.py",["week5_base_paper_"+s+".csv" for s in
                       ["summary","cv_summary","runs","cv_folds","index_check","label_check","to_guard"]])],
    "safety":[
        app("lepdguard","lepd_guard_eval.py",["week6_lepd_guard_5splits.csv","week6_lepd_guard_summary.csv"]),
        app("checkfirst","check_first_workload.py",["week7_check_first_workload_5splits.csv","week7_check_first_workload_summary.csv"])],
    "models":[lab("extended","06_extended_eval.py",["extended_"+s+".csv" for s in
            ["splits","summary","roc_seed0","strength_splits","strength_summary","greedy_splits","greedy_summary",
             "confusion_splits","confusion_total","confusion_disguised_splits","confusion_disguised_total"]],
             "10","5","10000",str(workers))],
    "folds":[lab("grouped","07_grouped_cv.py",["grouped_cv_folds.csv","grouped_cv_summary.csv"])],
    "tuning":[lab("selector","11_select.py",["boruta_features.csv"]),
              lab("tuning","03_tuning.py",["tuning_trials.csv","tuning_pareto.csv","tuned_params.json","strict_partitions.csv"],str(workers)),
              lab("holdout","15_holdout.py",["tuning_summary.csv","holdout_tests.csv","holdout_predictions.csv"])],
    "external":[lab("transfer","14_transfer.py",["transfer_feature_means.csv","transfer_metrics.csv"]),
                lab("scale","12_scale.py",["phi_full_audit.json","phi_full_models.csv","phi_partitions.csv.gz"]),
                lab("bulk","13_bulk.py",["phi_bulk_models.csv","phi_bulk_partitions.csv.gz"],str(min(3,workers)))],
    "interpret":[lab("explain","08_split_sensitivity_shap.py",["split_sensitivity_splits.csv","split_sensitivity_summary.csv",
                    "shap_easy_view.csv","shap_hard_view.csv","meta_coefficients.csv","worked_cases.csv"]),
        lab("meta","meta_shap.py",["shap_meta.csv"])],
    "report":[lab("tables","10_report_tables.py",["report_tables/"+x for x in [
          "table04_protocols.csv","table07_paper.csv","table08_grouped.csv","table09_B1_metrics.csv",
          "table10_matched.csv","table11_ablation.csv","table12_sensitivity.csv","table13_unseen.csv",
          "table14_guards.csv","table15_cost.csv","table15_tuning.csv","tableB1_disguised.csv",
          "tableB2_corrected_tests.csv","figureB1_counts_clean.csv","figureB1_counts_disguised.csv",
          "compare_table10.csv","compare_table14.csv","section3_audit.csv","verification.txt"]]),
        lab("figures","09_report_figures.py",["figures/fig_"+x+".png" for x in
            ["roc","strength","confusion","confusion_disguised","matched","box","pareto","shap","guard"]])]
    }

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def environment():
    return {"python":platform.python_version(),"platform":platform.platform(),"source":"f05e1d0 + revised validation",
            "packages":{k:version(k) for k in ["Boruta","numpy","pandas","scipy","scikit-learn","imbalanced-learn",
                        "shap","matplotlib","optuna","streamlit","pytest","pytest-cov","bandit","joblib"]}}

def signature():
    h=hashlib.sha256(json.dumps(environment(),sort_keys=True).encode())
    for pattern in ["*.py","requirements*.txt","config/*.json","src/lepd/*.py","app/*.py","scripts/*.py",
                    "tests/*.py","data/eval/*.csv","reference/*.csv",EXP+"/scripts/*.py",EXP+"/src/*.py"]:
        for p in sorted(ROOT.glob(pattern)):
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()

def hashes(names):
    return {n:digest(ROOT/n) for n in names if (ROOT/n).is_file()}

def record(spec, signature_value):
    name,cmd,files=spec
    out=hashes(files)
    if set(out)!=set(files):
        raise FileNotFoundError(f"Missing output for {name}: {set(files)-set(out)}")
    P.mkdir(exist_ok=True)
    marker=P/(name+".json")
    tmp=marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(step=name,command=cmd,source=signature_value,files=out,
        checked_utc=datetime.now(timezone.utc).isoformat()),indent=2),encoding="utf-8")
    tmp.replace(marker)

def valid(spec, signature_value):
    name,cmd,files=spec
    marker=P/(name+".json")
    if not marker.is_file() or not (ROOT/"logs"/(name+".log")).exists():
        return False
    try:
        cache=json.loads(marker.read_text(encoding="utf-8"))
    except (OSError,ValueError):
        return False
    # Worker count only changes parallel scheduling, not the requested experimental design.
    return (cache["source"]==signature_value and set(cache["files"])==set(files)
            and hashes(files)==cache["files"])

def execute(spec, key, resume=True):
    name,cmd,files=spec
    if resume and name not in {"datasets","case","case_disguised","validation","tables","figures"} and valid(spec,key):
        print("Verified prior outputs for",name,flush=True)
        return
    print("Running",name,flush=True)
    marker=P/(name+".json")
    marker.unlink(missing_ok=True)
    env=os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[k]="1"
    env.update(MPLBACKEND="Agg",PYTHONHASHSEED="0",PYTHONUNBUFFERED="1",PYTHONUTF8="1")
    if name=="extended" and not resume:
        cache_dir=ROOT/ER/"splits"
        if cache_dir.is_dir():
            archive=P / datetime.now(timezone.utc).strftime("prior_splits_%Y%m%d_%H%M%S_%f")
            cache_dir.rename(archive)
    logpath=ROOT/"logs"/(name+".log")
    with logpath.open("w",encoding="utf-8") as log:
        proc=subprocess.Popen([sys.executable,*cmd],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace")
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if name in {"case","case_disguised","validation","datasets","tables","figures"} or (
                 line.startswith(("Trial ","Reusing checked split","Two views","Train ","Finished scoring","Fitted","Reference ","Confirmed:")) or
                 ("done" in line and len(line)<90) or (" LEPD model " in line and len(line)<145)):
                print(" ",line.rstrip(),flush=True)
        if proc.wait()!=0:
            raise RuntimeError(f"{name} failed. Inspect {logpath}.\n"+logpath.read_text(encoding="utf-8")[-2200:])
    record(spec,key)
    print("Completed",name,flush=True)

def export(mode, workers, key):
    outputs=set()
    completed=[]
    for group in (FULL if mode=="full" else BASE):
        for spec in tasks(workers)[group]:
            if not valid(spec,key):
                raise RuntimeError("Run the missing or changed stage before exporting: "+group+" / "+spec[0])
            name,cmd,files=spec
            completed.append(json.loads((P/(name+".json")).read_text(encoding="utf-8")))
            outputs.update(n for n in files if not n.startswith("models/"))
            outputs.add("logs/"+name+".log")
    dest=ROOT/("LEPD_"+mode+"_results.zip")
    manifest=dict(mode=mode,environment=environment(),source_fingerprint=key,
                  checkpoints=completed,outputs=hashes(sorted(outputs)))
    (ROOT/"results"/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    with zipfile.ZipFile(dest.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED) as z:
        for n in sorted(outputs|{"results/run_manifest.json"}):
            z.write(ROOT/n,n)
    dest.with_suffix(".tmp").replace(dest)
    print("Results saved to",dest,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["demo","full"],default="full")
    parser.add_argument("--stage",choices=FULL+["export","all"],default="all")
    parser.add_argument("--workers",type=int,choices=range(1,5),default=1)
    parser.add_argument("--fresh",action="store_true",help="Ignore completed stage markers and retrain each split.")
    args=parser.parse_args()
    for n in ["models","results","logs",ER,".progress","data/raw",EXP+"/data"]:
        (ROOT/n).mkdir(parents=True,exist_ok=True)
    groups=FULL if args.mode=="full" else BASE
    if args.stage not in groups+["export","all"]:
        parser.error("Choose full mode for this stage")
    key=signature()
    for group in groups:
        if args.stage in ("all",group):
            for spec in tasks(args.workers)[group]:
                execute(spec,key,resume=not args.fresh)
    if args.stage in ("export","all"):
        export(args.mode,args.workers,key)

if __name__=="__main__":
    main()
