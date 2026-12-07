"""Runs the whole project in order. Takes about 20-30 minutes on a laptop."""
import subprocess, sys
for s in ["01_fair_testing.py", "02_attack_test.py", "03_tuning.py", "04_make_charts.py"]:
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, f"scripts/{s}"], check=True)
