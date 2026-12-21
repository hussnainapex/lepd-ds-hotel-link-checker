"""Speed and size check for objective P7 (verdict < 1 s, model < 5 MB, link check offline).
Week 5 adds: a cold start in a new process (Python start + imports + checked model load), repeated 5 times, and the
peak memory of that process, as the closest check to a slower hotel PC that we can run (no hotel PC was available).
Run from the repository root after train.py:  python scripts/measure_speed.py [week3|week5]"""
import platform
import subprocess  # nosec B404: only runs this project's own Python with a fixed command (no user input)
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import sklearn.ensemble, sklearn.neighbors, sklearn.tree, sklearn.linear_model, sklearn.preprocessing  # noqa: E402,F401  (library import is not part of the model load)
import pandas as pd  # noqa: E402

from lepd.features import FEATURES  # noqa: E402
from lepd.lookalike import SCENARIOS, check, load_trusted  # noqa: E402
from lepd.integrity import load_checked  # noqa: E402
from lepd.verdict import combine  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "week3"

MODEL = ROOT / "models" / "phishnet_guard.joblib"
RECORDS = ROOT / "results" / "demo_test_records.csv"
REPEAT = 200

trusted = load_trusted()
rows = []

# Check A + verdict engine on the 8 hotel scenarios (text only, no network)
t0 = time.perf_counter()
for _ in range(REPEAT):
    for _sid, _d, link, _e in SCENARIOS:
        combine(link_result=check(link, trusted))
n = REPEAT * len(SCENARIOS)
rows.append(["link check + verdict (Check A)", n, 1000 * (time.perf_counter() - t0) / n])

# model load (once, when the app starts)
t0 = time.perf_counter()
guard = load_checked(MODEL)
rows.append(["model load (app start, once)", 1, 1000 * (time.perf_counter() - t0)])

# Check B + verdict engine on single website records, as in the app
recs = pd.read_csv(RECORDS).head(100)
t0 = time.perf_counter()
for _, rec in recs.iterrows():
    labels, p = guard.verdicts(rec[FEATURES].to_frame().T.astype(int), 0.01)
    combine(guard_label=labels[0], record=rec[FEATURES].to_dict(), p_phish=float(p[0]))
rows.append(["website record check + verdict (Check B)", len(recs), 1000 * (time.perf_counter() - t0) / len(recs)])

targets = ["< 1000 ms", "-", "< 1000 ms"]
if TAG != "week3":
    cold = ("import sys, time, psutil; t = time.perf_counter(); sys.path.insert(0, 'src'); "
            "import sklearn.ensemble, pandas; from lepd.integrity import load_checked; from lepd.lookalike import check; "
            "from lepd.verdict import combine; g = load_checked('models/phishnet_guard.joblib'); "
            "combine(link_result=check('https://admin.bookinq.com/x')); "
            "ms = (time.perf_counter() - t) * 1000; m = psutil.Process().memory_info(); "
            "peak = getattr(m, 'peak_wset', None) or __import__('resource').getrusage(0).ru_maxrss * 1024; "   # Windows / Linux
            "print(ms, peak / 1e6)")
    runs = []
    for _ in range(5):
        r = subprocess.run([sys.executable, "-c", cold], cwd=ROOT, capture_output=True, text=True)  # nosec B603: fixed command
        if r.returncode != 0:
            sys.exit("cold start failed:\n" + r.stderr)
        runs.append(r.stdout.split())
    ms = [float(r[0]) for r in runs]; mb = [float(r[1]) for r in runs]
    rows.append(["cold start in a new process (imports + checked model load + first verdict), max of 5", 5, max(ms)])
    rows.append(["peak memory of that process in MB (max of 5)", 5, max(mb)])
    targets += ["-", "-"]
out = pd.DataFrame(rows, columns=["operation", "runs", "mean_ms"])
out["mean_ms"] = out["mean_ms"].round(2)
out["target"] = targets
out["unit"] = ["ms"] * (len(out) - 1) + (["MB"] if TAG != "week3" else ["ms"])
out["model_file_MB"] = round(MODEL.stat().st_size / 1e6, 2)
out["machine"] = f"{platform.system()} {platform.release()}, Python {platform.python_version()}"
out.to_csv(ROOT / "results" / f"{TAG}_speed.csv", index=False)
print(out.to_string(index=False))
