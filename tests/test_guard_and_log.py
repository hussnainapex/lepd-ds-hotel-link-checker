import numpy as np
import pytest

from lepd.guard import CHECK, PHISHING, SAFE, Guard, conformal_quantile
from lepd.report_log import append, read
from lepd.verdict import Verdict


def test_conformal_quantile_uses_n_plus_one_rule():
    scores = np.arange(1, 101) / 100          # 0.01 ... 1.00
    assert conformal_quantile(scores, 0.05) == pytest.approx(0.96)
    assert conformal_quantile(scores, 0.0) == pytest.approx(1.00)


class FakeModel:
    def __init__(self, p):
        self.p = np.asarray(p)

    def predict_proba(self, X):
        return np.stack([1 - self.p, self.p], axis=1)


def test_three_way_verdicts():
    cal = {0: np.full(50, 0.2), 1: np.full(50, 0.2)}     # both cut-offs 0.2
    g = Guard(FakeModel([0.05, 0.95, 0.5]), cal)
    labels, _ = g.verdicts(np.zeros((3, 1)), alpha=0.05)
    assert list(labels) == [SAFE, PHISHING, CHECK]


def test_report_log_round_trip(tmp_path):
    f = tmp_path / "log.csv"
    v = Verdict("PHISHING", ["reason one", "reason two"], ["do not log in"], {"Check A (link check)": "PHISHING"})
    append(f, "https://admin.bookinq.com/x\nINJECTED", v, "high caution")
    rows = read(f)
    assert len(rows) == 1 and rows[0]["verdict"] == "PHISHING"
    assert "\n" not in rows[0]["link"]                    # no line injection into the log
    assert set(rows[0]) == {"timestamp_utc", "staff_role", "link", "verdict", "reasons", "risk_level", "check_a", "check_b"}


def test_report_log_blocks_spreadsheet_formulas(tmp_path):
    f = tmp_path / "log.csv"
    v = Verdict("CHECK FIRST", ["reason"], ["ask the manager"], {})
    append(f, '=HYPERLINK("http://evil.com","click")', v, "high caution")
    assert read(f)[0]["link"].startswith("'=")           # Excel shows it as text, it does not run
