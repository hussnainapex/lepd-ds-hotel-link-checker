# Full run on Google Colab

Final report run: `LEPD_Validation_v2.ipynb` (86 tests, see the main README). The notes below describe the earlier notebook.

`LEPD_V2_Integrated.ipynb` contains the same V2 run plus three extra model experiments (Step 1 tuning refit, Step 2
feature weights, Step 3 hybrid with Extra Trees) and an exploratory UCI 327 to UCI 379 comparison with feature alignment.
These extra results are exploratory and are not used in the final report. Set `MODE = "transfer"` to run only the
external comparison.


`LEPD_Full_Run_Colab.ipynb` runs the complete code of this repository on Google Colab and rebuilds every table
and figure of the final report. It does not contain its own copy of the code: it clones this repository, so the
commit it prints is the code that ran.

What it does, in order:

1. clones the repository (asks for a GitHub token only if the repository is private; the token is not saved);
2. installs `requirements-full.txt` (the same package versions as our Windows runs);
3. runs `scripts/get_data.py`, which downloads the UCI, PhiUSIIL and Kaggle files and checks each SHA-256;
4. runs the Week 1 to 7 scripts and `experiments/phishnet_ar/scripts/01` to `08` with the report's settings
   (10 UCI splits, 5 PhiUSIIL splits of 10,000 rows, 40 tuning trials, alpha 5%, 2% and 1%);
5. runs the 81 tests of that earlier run with coverage and the bandit scan;
6. draws the report figures (`09_report_figures.py`) and rebuilds every report table (`10_report_tables.py`),
   then compares each table with the results stored in this repository.

How to run: open the notebook in Colab, then Runtime > Run all. Results are copied to Google Drive after every
step, so after a disconnect Run all continues from the first unfinished step. The full run takes several hours.

Numbers can differ slightly from the stored results: the Colab machine is Linux with different CPUs, and a few
models (k-nearest neighbours on the 9 hard signs, which have many tied distances) can break ties differently.
Time, speed and file size depend on the machine and are left out of the comparison.
