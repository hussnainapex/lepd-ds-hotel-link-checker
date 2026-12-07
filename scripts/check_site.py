"""Week 6: check one link and/or one website record from the command line (no interface needed).

Check A looks at the link text (look-alike of a trusted booking platform). Check B is the LEPD model with the CHECK
FIRST layer, applied to a website record (the 30 signs). The verdict engine shows the strongest warning, up to three
plain-English reasons and the safe next step. --report writes the case to the Report to IT log.

Examples (from the repository root, after python scripts/train_lepd.py):
  python scripts/check_site.py --link https://admin.bookinq.com/login
  python scripts/check_site.py --record 3
  python scripts/check_site.py --record 3 --disguised          (the same website after a page-clone disguise)
  python scripts/check_site.py --link https://example.org --record 3 --risk "medium caution" --report
  python scripts/check_site.py --list 10                       (first 10 test websites with their true label)"""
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
from lepd.report_log import append  # noqa: E402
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
    a = ap.parse_args(argv)

    recs = pd.read_csv(RECORDS[a.disguised], index_col="record_id") if (a.record is not None or a.list) else None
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
        append(ROOT / SETTINGS["report_log_path"], a.link or f"website record {a.record}", v, a.risk, "front desk",
               SETTINGS["max_link_length"])
        print(f"\nReported to IT: {SETTINGS['report_log_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
