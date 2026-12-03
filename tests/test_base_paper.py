"""Week 5: the base paper set-up is rebuilt as the paper describes it."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bpc", ROOT / "scripts" / "base_paper_comparison.py")
bpc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bpc)


def test_paper_features_are_the_24_named_boruta_signs():
    assert len(bpc.PAPER_FEATURES) == 24
    assert not set(bpc.REJECTED) & set(bpc.PAPER_FEATURES)
    assert "Index" not in bpc.PAPER_FEATURES


def test_final_model_uses_the_paper_optuna_parameters():
    meta = bpc.phishnet_paper(0, only_stack=True).final_estimator
    assert (meta.C, meta.penalty, meta.solver) == (0.0337, "l2", "saga")
    assert [n for n, _ in bpc.phishnet_paper(0, only_stack=True).estimators] == ["gb", "knn", "dt"]


def test_over_sampling_comes_after_scaling_and_only_in_training():
    steps = [type(s).__name__ for _, s in bpc.pipe(bpc.models(0)["Decision tree"], 0).steps]
    assert steps == ["MinMaxScaler", "RandomOverSampler", "DecisionTreeClassifier"]


def test_missed_phishing_is_one_minus_recall():
    y = np.array([1, 1, 1, 1, 0, 0])
    p = np.array([1, 1, 1, 0, 0, 1])
    s = bpc.scores(y, p)
    assert round(s["missed_phishing_%"], 2) == 25.0 and round(s["recall_%"], 2) == 75.0
