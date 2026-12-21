# Environment set-up (Week 1)

| Item | Choice | Why |
|---|---|---|
| OS | Windows 10 (64-bit) | Same as a typical hotel front-desk PC |
| Python | 3.14.6 in a virtual environment (`.venv`) | Isolates project packages; same versions for every member |
| Packages | pinned in `requirements.txt` (pandas, numpy, scipy, scikit-learn, imbalanced-learn, joblib, streamlit, pytest) | Reproducible results; versions recorded as evidence |
| Editor | VS Code | Free, Git integration |
| Version control | Git + GitHub (public repository; team members push as collaborators) | Mandatory for the assessment; history shows incremental progress |
| UI | Streamlit | Simple local web screen, no front-end code needed |
| Tests | pytest | Fast unit tests for rules and calculations |

## Steps used

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip freeze > results/pip_freeze.txt
python --version > results/python_version.txt
```

## Repository rules agreed

* `main` holds working code only; work happens in small commits with clear messages.
* The dataset, trained models and real report logs are never committed (`.gitignore`).
* Every result quoted in a project log comes from a script in `scripts/` and is saved in `results/`.
