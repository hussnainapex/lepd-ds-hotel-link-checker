"""Final UCI test. Only frozen configurations are fitted here. No test-based selection."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from src.validation import E,setup,stack,metrics,SEED
def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted
X,y,dev,test=setup()
rows=pd.read_csv(E/'strict_partitions.csv')
assert np.array_equal(rows.query('partition=="development"').uci_deduplicated_row,dev)
assert np.array_equal(rows.query('partition=="test"').uci_deduplicated_row,test)
frozen=json.loads((E/'tuned_params.json').read_text())
assert frozen['seed']==SEED and frozen['test_rows']==len(test) and frozen['development_rows']==len(dev)
selection=pd.read_csv(E/'boruta_features.csv')
assert list(selection.feature)==list(X)
all_cols=list(X)
paper=list(selection.loc[selection.paper_subset,'feature'])
boruta=list(selection.loc[selection.confirmed,'feature'])
runs=[('Reference',all_cols,{}),('Accuracy choice',all_cols,frozen['most_accurate']),
      ('Speed choice',all_cols,frozen['fastest_as_accurate']),('Paper subset',paper,{}),('Boruta subset',boruta,{})]
scores=pd.DataFrame({'uci_deduplicated_row':test,'phishing':y[test]})
summary=[]
for name,cols,params in runs:
    A=X.iloc[dev][cols]
    B=X.iloc[test][cols]
    start=time.perf_counter()
    m=stack(**params).fit(A,y[dev])
    training=time.perf_counter()-start
    p=m.predict_proba(B)[:,1]
    scores[name]=p
    durations=[]
    for _ in range(7):
        start=time.perf_counter()
        m.predict(B)
        durations.append((time.perf_counter()-start)*1e6/len(B))
    row={'model':name,'features':len(cols),'training_rows':len(dev),'train_s':training,
         'predict_ms_per_1000_sites':float(np.median(durations)),**metrics(y[test],p)}
    ci=binomtest(row['tn']+row['tp'],row['n']).proportion_ci(method='wilson')
    row.update({'accuracy_lo_%':ci.low*100,'accuracy_hi_%':ci.high*100})
    summary.append(row)
    print(name,row['accuracy_%'],row['predict_ms_per_1000_sites'],flush=True)
summary=pd.DataFrame(summary)
summary.to_csv(E/'tuning_summary.csv',index=False)
scores.to_csv(E/'holdout_predictions.csv',index=False)
tests=[]
for ref,alt in [('Reference','Accuracy choice'),('Reference','Speed choice'),('Paper subset','Boruta subset')]:
    a=(scores[ref].to_numpy()>=.5)==y[test]
    b=(scores[alt].to_numpy()>=.5)==y[test]
    plus=int((~a&b).sum())
    minus=int((a&~b).sum())
    p=binomtest(plus,plus+minus,.5).pvalue if plus+minus else 1.0
    tests.append({'reference':ref,'candidate':alt,'difference_pp':100*(b.mean()-a.mean()),
        'new_correct':plus,'new_errors':minus,'mcnemar_exact_p':p})
q=pd.DataFrame(tests)
q['holm_p']=holm(q.mcnemar_exact_p.to_numpy())
q.to_csv(E/'holdout_tests.csv',index=False)
print(q.to_string(index=False))
