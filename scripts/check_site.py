"""Week 6: check one link and/or one website record from the command line (no interface needed).

Check A looks at the link text (look-alike of a trusted booking platform). Check B is the LEPD model with the CHECK
FIRST layer, applied to a website record (the 30 signs). The verdict engine shows the strongest warning, up to three
plain-English reasons and the safe next step. --report writes the case to the Report to IT log.

Examples (from the repository root, after python scripts/train_lepd.py):
  python scripts/check_site.py --link https://admin.bookinq.com/login
  python scripts/check_site.py --record 3
  python scripts/check_site.py --record 3 --disguised          (the same website after a page-clone disguise)
  python scripts/check_site.py --link https://example.org --record 3 --risk "medium caution" --report
  python scripts/check_site.py --list 10                       (first 10 test websites with their true label)
  python scripts/check_site.py --verify-log                    (tamper check of the Report to IT log)
  python scripts/check_site.py --clean-log                     (retention rule: delete rows older than 90 days)"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from lepd.features import FEATURES  # noqa: E402
from lepd.integrity import ModelIntegrityError, load_checked  # noqa: E402
from lepd.lepd_model import trust_reason  # noqa: E402
from lepd.lookalike import check, load_trusted  # noqa: E402
from lepd.report_log import append, purge_older_than, verify  # noqa: E402
from lepd.verdict import combine  # noqa: E402

SETTINGS = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
MODEL = ROOT / "models" / "lepd_guard.joblib"
RECORDS = {False: ROOT / "results" / "lepd_test_records.csv", True: ROOT / "results" / "lepd_test_records_disguised.csv"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LEPD-DS Hotel Link Checker, command-line check")
    ap.add_argument("--link", help="link to check (Check A)")
    ap.add_argument("--record", type=int, help="record_id of a held-out test website (Check B)")
    ap.add_argument("--disguised", action="store_true", help="use the page-clone disguised version of the record")
    ap.add_argument("--risk", default=SETTINGS["default_risk_level"], choices=list(SETTINGS["risk_levels"]))
    ap.add_argument("--report", action="store_true", help="write the case to the Report to IT log")
    ap.add_argument("--list", type=int, metavar="N", help="show the first N test websites and stop")
    ap.add_argument("--verify-log", action="store_true", help="check the Report to IT log for changed or deleted rows")
    ap.add_argument("--clean-log", action="store_true", help="apply the retention rule: delete log rows older than the set days")
    a = ap.parse_args(argv)

    log_path = ROOT / SETTINGS["report_log_path"]
    if a.verify_log or a.clean_log:
        if a.clean_log:
            days = SETTINGS["report_log_retention_days"]
            print(f"Retention rule: {purge_older_than(log_path, days)} rows older than {days} days removed.")
        if a.verify_log:
            ok, msg = verify(log_path)
            print(("Log intact: " if ok else "Log problem: ") + msg)
            return 0 if ok else 3
        return 0

    recs = None
    if a.record is not None or a.list:
        if not RECORDS[a.disguised].exists():
            print("The test website records are not there yet. Run: python scripts/train_lepd.py")
            return 2
        recs = pd.read_csv(RECORDS[a.disguised], index_col="record_id")
    if a.record is not None and a.record not in recs.index:
        print(f"There is no test website with record {a.record}. See the list with: python scripts/check_site.py --list 10")
        return 2
    if a.list:
        print(recs[["is_phishing"]].head(a.list).to_string())
        return 0
    if a.link is None and a.record is None:
        ap.error("give --link, --record or both")

    link_result = check(a.link, load_trusted()) if a.link else None
    guard_label = rec = p = None
    extra = []
    if a.record is not None:
        try:
            guard = load_checked(MODEL)
        except (ModelIntegrityError, FileNotFoundError) as e:
            print(f"Check B is switched off: {e}")
            return 2
        alpha = SETTINGS["risk_levels"][a.risk]
        row = recs.loc[[a.record], FEATURES].astype(int)
        labels, ps = guard.verdicts(row, alpha)
        guard_label, p, rec = labels[0], float(ps[0]), row.iloc[0].to_dict()
        pe, ph = guard.model.branch_scores(row)
        r = trust_reason(float(pe[0]), float(ph[0]))
        if r and guard_label != "SAFE":
            extra = [r]
        print(f"Check B views: easy-to-fake {pe[0]:.2f}, hard-to-fake {ph[0]:.2f}, combined {p:.2f} "
              f"(risk level {a.risk}, alpha {alpha}); true label: {'phishing' if recs.loc[a.record, 'is_phishing'] else 'legitimate'}")

    v = combine(link_result=link_result, guard_label=guard_label, record=rec, p_phish=p,
                check_b_name="Check B (LEPD model + CHECK FIRST)")
    if extra:
        v.reasons = (extra + v.reasons)[:3]
    print(f"\nVERDICT: {v.label}")
    for k, s in v.sources.items():
        print(f"  {k}: {s}")
    print("Reasons:")
    for s in v.reasons:
        print(f"  - {s}")
    print("What to do:")
    for s in v.actions:
        print(f"  - {s}")
    if a.report:
        append(log_path, a.link or f"website record {a.record}", v, a.risk, "front desk",
               SETTINGS["max_link_length"])
        print(f"\nReported to IT: {SETTINGS['report_log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
