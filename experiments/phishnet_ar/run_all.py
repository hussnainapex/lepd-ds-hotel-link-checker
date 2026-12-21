"""Runs every LEPD experiment in order (scripts 01 to 10). Takes several hours on a laptop; scripts 06 to 08 are the longest."""
import subprocess, sys
for s in ["01_fair_testing.py", "02_attack_test.py", "03_tuning.py", "04_make_charts.py", "05_significance.py",
          "06_extended_eval.py", "07_grouped_cv.py", "08_split_sensitivity_shap.py", "09_report_figures.py", "10_report_tables.py"]:
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, f"scripts/{s}"], check=True)
