"""Week 5: rebuild logs/sample_report_log.csv in the hash-chained format from the written hotel scenarios
(only the risky ones, as staff would report them), then verify the chain.
Run from the repository root:  python scripts/make_sample_log.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lepd.lookalike import SCENARIOS, check, load_trusted  # noqa: E402
from lepd.report_log import append, verify  # noqa: E402
from lepd.verdict import combine  # noqa: E402

out = ROOT / "logs" / "sample_report_log.csv"
out.unlink(missing_ok=True)
trusted = load_trusted()
for _sid, _desc, link, _exp in SCENARIOS:
    v = combine(link_result=check(link, trusted))
    if v.label != "SAFE":
        append(out, link, v, "high caution", "front desk")
print(verify(out)[1])
