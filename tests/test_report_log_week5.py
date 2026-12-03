"""Week 5: tamper-evident Report to IT log (hash chain) and the retention rule."""
from lepd.report_log import append, purge_older_than, read, verify
from lepd.verdict import Verdict


def _three_rows(f):
    for i, lab in enumerate(["PHISHING", "CHECK FIRST", "PHISHING"]):
        append(f, f"https://bad{i}.example/x", Verdict(lab, ["r"], ["a"], {}), "high caution")


def test_log_chain_verifies(tmp_path):
    f = tmp_path / "log.csv"; _three_rows(f)
    ok, msg = verify(f)
    assert ok and "All 3 rows" in msg


def test_edited_row_is_detected(tmp_path):
    f = tmp_path / "log.csv"; _three_rows(f)
    f.write_text(f.read_text(encoding="utf-8").replace("https://bad1.example/x", "https://good.example/x"), encoding="utf-8")
    ok, msg = verify(f)
    assert not ok and "Line 3" in msg


def test_deleted_row_is_detected(tmp_path):
    f = tmp_path / "log.csv"; _three_rows(f)
    lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
    f.write_text("".join(lines[:2] + lines[3:]), encoding="utf-8")       # delete the second case
    ok, msg = verify(f)
    assert not ok and "deleted" in msg


def test_retention_removes_old_rows_and_chain_still_verifies(tmp_path):
    from datetime import datetime, timedelta, timezone
    f = tmp_path / "log.csv"; _three_rows(f)
    later = datetime.now(timezone.utc) + timedelta(days=91)
    assert purge_older_than(f, 90, now=later) == 3 and read(f) == []
    _three_rows(f)
    assert purge_older_than(f, 90) == 0 and verify(f)[0]
