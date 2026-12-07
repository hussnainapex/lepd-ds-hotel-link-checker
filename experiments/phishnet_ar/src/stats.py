"""Corrected resampled t-test (Nadeau & Bengio, 2003) for comparing two models over repeated splits."""
import numpy as np
from scipy import stats


def corrected_ttest(a, b, test_frac=0.2):
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), float("nan")
    t = d.mean() / np.sqrt((1 / k + test_frac / (1 - test_frac)) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(d.mean()), float(p)
