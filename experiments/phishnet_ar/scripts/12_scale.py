"""Full PhiUSIIL supplement. Refit on all development groups using histogram trees.
The primary five-model report experiment is retained separately.
"""
from pathlib import Path
import sys,json,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_curve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from src.validation import E, SEED, metrics
from src.data import PHIUSIIL_FILE,PHI_EASY,PHI_HARD
from src.attacks import attack_aware, disguise
from src.models import _logit

easy=PHI_EASY
hard=[k for k in PHI_HARD if k not in ['TLDLegitimateProb','URLCharProb']]
cols=easy+hard
df=pd.read_csv(PHIUSIIL_FILE,usecols=cols+['Domain','label'])
assert len(df)==235795 and set(df.label)=={0,1} and not df.isna().any().any()
dom=df.Domain.str.lower().str.strip().str.strip('.').str.replace(r'^www\.','',regex=True)
# Connect every identical vector and normalised hostname BEFORE discarding repeats.
# A shared domain or feature vector cannot appear on both sides of a partition.
def group_ids(raw):
    n=len(raw)
    e=np.arange(n)
    first=pd.Series(e).groupby(dom,sort=False).transform('min').to_numpy()
    vector=pd.util.hash_pandas_object(raw[cols],index=False)
    same=pd.Series(e).groupby(vector,sort=False).transform('min').to_numpy()
    edges=coo_matrix((np.ones(2*n,dtype='int8'),(np.r_[e,e],np.r_[first,same])),shape=(n,n))
    return connected_components(edges, directed=False)[1]
groups=group_ids(df)
conflicting=df.duplicated(cols,keep=False) & df.groupby(cols,sort=False)['label'].transform('nunique').gt(1)
keep=~(conflicting|df.duplicated(cols))
ids=np.flatnonzero(keep)
X=df.loc[keep,cols].reset_index(drop=True).astype('float64')
y=(df.loc[keep,'label'].to_numpy()==0).astype(int)
g=groups[ids]
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,g))
assert set(g[a]).isdisjoint(g[b]) and not X.duplicated().any()
assert set(dom.iloc[ids[a]]).isdisjoint(dom.iloc[ids[b]])
assert len(a)+len(b)==len(ids)
audit={'input':len(df),'excluded_conflicting':int(conflicting.sum()),'duplicate_rows_removed':int((~keep&~conflicting).sum()),
       'retained':len(X),'train':len(a),'test':len(b),'features':len(cols),'train_phishing':int(y[a].sum()),
       'test_phishing':int(y[b].sum()),'shared_hostnames':0,'shared_vectors':0,'grouping':'hostname or identical 47-feature input',
       'excluded_predictors':['URLSimilarityIndex','URLCharProb','TLDLegitimateProb']}
print(audit,flush=True)
(E/'phi_full_audit.json').write_text(json.dumps(audit,indent=2))
assign=np.full(len(df),'duplicate',dtype='<U12')
assign[ids[a]]='train'
assign[ids[b]]='test'
assign[conflicting]='conflict'
pd.DataFrame({'source_row':np.arange(len(df)),'group_id':groups,'partition':assign}).to_csv(E/'phi_partitions.csv.gz',index=False)
del df,dom,groups
gc.collect()
train,test=X.iloc[a].reset_index(drop=True),X.iloc[b].reset_index(drop=True)
yt,ye=y[a],y[b]
target=test.copy()
target.loc[ye==1,easy]=disguise(test[ye==1],easy,train[yt==0],np.random.default_rng(SEED))[easy].to_numpy()
def model():
    return HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=23,max_bins=64,learning_rate=.1,
        early_stopping=False,l2_regularization=1.,class_weight='balanced',random_state=SEED)
def logodds(p):
    e,h=_logit(p[:,0]),_logit(p[:,1])
    return np.column_stack([e,h,e*h])
def prob(m,x):
    return m.predict_proba(x)[:,1]
def full_stack(aug):
    # Hold out ORIGINAL groups first. Build synthetic copies only on each training fold.
    meta=np.full((len(train),2),np.nan)
    for i,(tr,va) in enumerate(GroupKFold(3).split(train,yt,g[a])):
        assert set(g[a][tr]).isdisjoint(g[a][va])
        z,t=train.iloc[tr],yt[tr]
        if aug:
            z,t=attack_aware(z,t,easy,np.random.default_rng(SEED+i))
        for j,features in enumerate((easy,hard)):
            branch=model().fit(z[features],t)
            meta[va,j]=prob(branch,train.iloc[va][features])
        print('Two views, augmentation',aug,'fold',i+1,flush=True)
        del z,t
    assert np.isfinite(meta).all()
    final=LogisticRegression(max_iter=2000,random_state=SEED).fit(logodds(meta),yt)
    train_final,t=attack_aware(train,yt,easy,np.random.default_rng(SEED)) if aug else (train,yt)
    parts=[model().fit(train_final[c],t) for c in [easy,hard]]
    def scores(A):
        return prob(final,logodds(np.column_stack([prob(m,A[c]) for m,c in zip(parts,[easy,hard])])))
    return scores(test),scores(target)
out=[]
def record(name,p,q):
    assert np.array_equal(p[ye==0],q[ye==0])
    row={'model':name,**metrics(ye,p),'disguised_recall_%':metrics(ye,q)['recall_%'],'disguised_auc':metrics(ye,q)['roc_auc']}
    # ROC summaries describe the test curve and are never used as deployable decision thresholds.
    fpr,tpr,_=roc_curve(ye,q,drop_intermediate=False)
    for cap in [1,5]:
        i=np.flatnonzero(fpr<=cap/100)[-1]
        row[f'achieved_fpr_at_{cap}_%']=100*fpr[i]
        row[f'caught_at_{cap}_%']=100*tpr[i]
    print(name,row['accuracy_%'],row['disguised_recall_%'],flush=True)
    out.append(row)
for name,features,aug in [('All features',cols,False),('Harder features',hard,False),('Augmentation only',cols,True)]:
    z,t=attack_aware(train,yt,easy,np.random.default_rng(SEED)) if aug else (train,yt)
    m=model().fit(z[features],t)
    record(name,prob(m,test[features]),prob(m,target[features]))
    del z,t,m
    gc.collect()
for name,aug in [('Two views only',False),('Two views + augmentation',True)]:
    record(name,*full_stack(aug))
pd.DataFrame(out).to_csv(E/'phi_full_models.csv',index=False)
