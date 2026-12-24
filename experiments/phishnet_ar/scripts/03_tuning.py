"""Optimise on UCI development rows only. Freeze the two choices before final testing."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.validation import E, SEED, setup, stack
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
import optuna
import pandas as pd
import numpy as np
POP = 8
N = 40
optuna.logging.set_verbosity(optuna.logging.WARNING)
X,y,dev,test = setup()
X,y = X.iloc[dev].reset_index(drop=True), y[dev]
folds = list(StratifiedKFold(3,shuffle=True,random_state=SEED+1).split(X,y))
fold_id = np.full(len(dev),-1)
for i,(tr,va) in enumerate(folds):
    assert set(dev[tr]).isdisjoint(dev[va]) and set(dev[va]).isdisjoint(test)
    fold_id[va]=i
pd.DataFrame({'uci_deduplicated_row':np.r_[dev,test],'partition':['development']*len(dev)+['test']*len(test),
              'validation_fold':np.r_[fold_id,np.full(len(test),-1)]}).to_csv(E/'strict_partitions.csv',index=False)

def parameters(t):
    p = {'gb_n':t.suggest_int('gb_n',50,300,step=25),'gb_lr':t.suggest_float('gb_lr',.02,.3,log=True),
         'gb_depth':t.suggest_int('gb_depth',2,6),'use_knn':t.suggest_categorical('use_knn',[True,False]),
         'dt_depth':t.suggest_int('dt_depth',3,30),'C':t.suggest_float('C',1e-3,10,log=True)}
    if p['use_knn']:
        p['knn_k']=t.suggest_int('knn_k',3,25)
    return p
def evaluate(params):
    acc,lat=[],[]
    for tr,va in folds:
        m=stack(**params).fit(X.iloc[tr],y[tr])
        b=X.iloc[va]
        pred=m.predict(b)
        acc.append(float(100*(pred==y[va]).mean()))
        times=[]
        for _ in range(3):
            start=time.perf_counter()
            m.predict(b)
            times.append((time.perf_counter()-start)*1e6/len(b))
        lat.append(float(np.median(times)))
    return float(np.mean(acc)),float(np.mean(lat))

# A reference point outside the sampler keeps all five generations complete.
ref=evaluate({})
print('Reference CV score and ms per 1000',ref,flush=True)
workers=max(1,min(POP,int(sys.argv[1]) if len(sys.argv)>1 else 2))
sampler=optuna.samplers.NSGAIISampler(seed=SEED,population_size=POP)
study=optuna.create_study(directions=['maximize','minimize'],sampler=sampler)
rows=[]
for batch in range(N//POP):
    trials=[study.ask() for _ in range(POP)]
    ps=[parameters(t) for t in trials]
    results=Parallel(n_jobs=workers)(delayed(evaluate)(p) for p in ps)
    for t,p,r in zip(trials,ps,results):
        done=study.tell(t,r)
        gen=done.system_attrs.get('NSGAIISampler:generation')
        assert gen==batch, (gen,batch)
        rows.append(dict(number=done.number,generation=gen,state=done.state.name,values_0=r[0],values_1=r[1],**p))
    print(f'Trial {len(rows)} of {N} complete. NSGA-II generation {batch}.',flush=True)
    pd.DataFrame(rows).to_csv(E/'tuning_trials.csv',index=False)
pareto=sorted(study.best_trials,key=lambda t:(-t.values[0],t.values[1],t.number))
pd.DataFrame([{'trial':t.number,'cv_accuracy_%':t.values[0],'predict_ms_per_1000_sites':t.values[1],**t.params}
               for t in pareto]).to_csv(E/'tuning_pareto.csv',index=False)
eligible=[t for t in pareto if t.values[0]>=ref[0]]
best=pareto[0]
fast=min(eligible,key=lambda t:t.values[1]) if eligible else None
frozen={'development_rows':len(dev),'test_rows':len(test),'population':POP,'trial_count':N,'seed':SEED,
        'reference_cv':list(ref),'most_accurate':best.params,'best_trial':best.number,
        'fastest_as_accurate':fast.params if fast else {},'fast_trial':fast.number if fast else None}
(E/'tuned_params.json').write_text(json.dumps(frozen,indent=2))
print('Frozen choices',frozen)
