"""Evaluate Check A on the team's fixed cases without visiting those links.
The fixture contains only class and input, never a stored prediction.
Only counts are exported. The categories use the original project definitions.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lepd.lookalike import check, load_trusted

frame = pd.read_csv(ROOT / "data/eval/link_cases.csv")
trusted = load_trusted()
frame['verdict'] = [check(x, trusted).verdict for x in frame['link']]
warning = frame.verdict.isin(['PHISHING','CHECK FIRST'])
frame['correct'] = ((frame['set'].eq('attack') & warning) |
                    (frame['set'].eq('normal') & ~warning) |
                    (frame['set'].eq('near-brand word') & frame.verdict.ne('PHISHING')))
t = frame.groupby('set',sort=False)['correct'].agg(cases='size', correct='sum')
t['correct_%'] = (t.correct / t.cases * 100).round(3)
t = t.join(pd.crosstab(frame['set'], frame.verdict))
t.to_csv(ROOT / 'results/link_validation.csv')
print(t.to_string())
