"""One full-corpus PhiUSIIL evaluation of the original five models (49 features).
Select development groups once, then score every other distinct vector in chunks.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from joblib import Parallel,delayed
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_curve
from imblearn.over_sampling import RandomOverSampler
from src.validation import SEED,E,metrics
from src.data import PHIUSIIL_FILE,PHI_EASY,PHI_HARD
from src.models import phishnet,TrustStack
from src.attacks import attack_aware,disguise

def fit_score(name,X,y,T,v):
    h,e=PHI_HARD,PHI_EASY
    A,r=X,y
    if name in ['LEPD model','Attack-aware training only']:
        A,r=attack_aware(X,y,e,np.random.default_rng(SEED))
    cols=h if name=='Hard features only' else list(X)
    m=TrustStack(e,h,SEED) if name in ['LEPD model','Stack by trust only'] else phishnet(SEED)
    m.fit(*RandomOverSampler(random_state=SEED).fit_resample(A[cols],r))
    print('Fitted',name,flush=True)
    def scores(B):
        return np.concatenate([m.predict_proba(B.iloc[j:j+4096][cols])[:,1] for j in range(0,len(B),4096)])
    normal=scores(T)
    hidden=normal.copy()
    hidden[v==1]=scores(disguise(T[v==1],e,X[y==0],np.random.default_rng(SEED+999)))
    row={'model':name,'training_rows':len(y),'train_phishing':int(y.sum()),**metrics(v,normal),
        'disguised_recall_%':metrics(v,hidden)['recall_%'],'disguised_auc':metrics(v,hidden)['roc_auc']}
    f,t,_=roc_curve(v,hidden,drop_intermediate=False)
    for cap in (1,5):
        k=np.flatnonzero(f<=cap/100)[-1]
        row[f'achieved_fpr_at_{cap}_%']=100*f[k]
        row[f'caught_at_{cap}_%']=100*t[k]
    print('Finished scoring',name,flush=True)
    return row

if __name__=='__main__':
    cols=PHI_EASY+PHI_HARD
    df=pd.read_csv(PHIUSIIL_FILE,usecols=cols+['label','Domain'])
    assignments=pd.read_csv(E/'phi_partitions.csv.gz')
    assert np.array_equal(assignments.source_row,np.arange(len(df)))
    keep=~df.duplicated(cols)
    assert len(df.drop_duplicates(cols+['label']))==keep.sum()==234651
    # The 47-feature connected components are stricter than equality of all 49 features.
    groups=assignments.loc[keep,'group_id'].to_numpy()
    domains=df.loc[keep,'Domain'].str.lower().str.strip().str.strip('.').str.replace(r'^www\.','',regex=True).to_numpy()
    X=df.loc[keep,cols].reset_index(drop=True)
    y=(df.loc[keep,'label'].to_numpy()==0).astype(int)
    a,b=next(GroupShuffleSplit(n_splits=1,train_size=.04,random_state=SEED).split(X,y,groups))
    assert set(groups[a]).isdisjoint(groups[b]) and set(domains[a]).isdisjoint(domains[b])
    assert len(a)+len(b)==len(X) and not X.duplicated().any()
    part=np.full(len(df),'duplicate',dtype='<U10')
    ids=np.flatnonzero(keep)
    part[ids[a]]='train'
    part[ids[b]]='test'
    assignments['partition']=part
    assignments.to_csv(E/'phi_bulk_partitions.csv.gz',index=False)
    print('Train',len(a),'Test',len(b),'Group overlap 0. Feature overlap 0.',flush=True)
    train=X.iloc[a].reset_index(drop=True)
    test=X.iloc[b].reset_index(drop=True)
    names=['LEPD model','Attack-aware training only','Stack by trust only','PhishNet 1.0','Hard features only']
    n=min(3,int(sys.argv[1])) if len(sys.argv)>1 else 1
    rows=Parallel(n_jobs=n)(delayed(fit_score)(name,train,y[a],test,y[b]) for name in names)
    pd.DataFrame(rows).to_csv(E/'phi_bulk_models.csv',index=False)
