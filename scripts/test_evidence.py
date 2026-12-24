"""Check that the test suite ran and gather results for the checker."""
from pathlib import Path
from xml.etree import ElementTree
import re
import json
import pandas as pd

root=Path(__file__).resolve().parents[1]
r=root/'results'
s=ElementTree.parse(r/'tests.xml').find('.//testsuite')
totals={k:int(s.get(k,0)) for k in ('tests','failures','errors','skipped')}
if totals["tests"]<86 or sum(totals[k] for k in ('failures','errors','skipped')):
    raise ValueError(f"Tests incomplete: {totals}")
coverage = re.search(r'(?m)^TOTAL\s+\d+\s+\d+\s+(\d+)%',(root/'logs/tests.log').read_text(encoding='utf-8'))
if not coverage:
    raise ValueError("Coverage was not reported")
scan=json.loads((r/'bandit.json').read_text(encoding='utf-8'))
if scan.get('errors') or scan['results']:
    raise ValueError('Inspect results/bandit.json before using the checker.')
scens=pd.read_csv(r/'week3_hotel_scenarios.csv')
txt=pd.read_csv(r/'link_validation.csv')
if len(scens)!=8 or not scens.correct.all() or txt.cases.sum()!=708:
    raise ValueError('Review Check A validation')
rows=[
    ('Automated tests passed',totals['tests'],'tests'),
    ('Line coverage for src/lepd',int(coverage.group(1)),'%'),
    ('Bandit findings in src/lepd and app',len(scan['results']),'findings'),
    ('Hotel scenarios correct',int(scens.correct.sum()),'of 8')
]
for _,row in txt.iterrows():
    rows.append(('Fixed Check A cases, '+row['set'],int(row.correct),'of '+str(row.cases)))
for logname in ['case','case_disguised']:
    result=(root/'logs'/f'{logname}.log').read_text(encoding='utf-8')
    if 'VERDICT: ' not in result or 'Reasons:' not in result or 'What to do:' not in result:
        raise ValueError(f"Incomplete verdict in {logname}")
out=pd.DataFrame(rows,columns=['check','value','unit'])
out.to_csv(r/'checker_validation.csv',index=False)
print(out.to_string(index=False))
