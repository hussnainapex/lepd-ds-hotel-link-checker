"""Week 3: run the 8 written hotel scenarios through Check A and the verdict engine.
Run from the repository root:  python scripts/run_scenarios.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from lepd.lookalike import SCENARIOS, check, load_trusted  # noqa: E402
from lepd.verdict import combine  # noqa: E402

trusted = load_trusted()
rows = []
for sid, desc, link, expected in SCENARIOS:
    a = check(link, trusted)
    v = combine(link_result=a)
    rows.append({"scenario": sid, "description": desc, "link": link, "expected_check_a": expected,
                 "check_a": a.verdict, "correct": a.verdict == expected, "final_verdict": v.label,
                 "reasons": " | ".join(v.reasons), "first_action": v.actions[0]})
R = pd.DataFrame(rows)
R.to_csv(ROOT / "results" / "week3_hotel_scenarios.csv", index=False)
for r in rows:
    print(f"{r['scenario']} {r['check_a']:12s} expected {r['expected_check_a']:12s} {'OK' if r['correct'] else 'WRONG'}  {r['link']}")
print(f"{int(R['correct'].sum())}/{len(R)} scenarios correct; saved results/week3_hotel_scenarios.csv")
