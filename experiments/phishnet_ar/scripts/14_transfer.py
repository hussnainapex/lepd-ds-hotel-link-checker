"""Independent-source stress test. UCI 327 development rows -> UCI 379.
Raw signs are passed through unchanged. Check schema drift before interpreting scores.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.io import arff
from src.validation import setup,ROOT,E,SEED,metrics,stack
from src.models import TrustStack
from src.attacks import attack_aware
from imblearn.over_sampling import RandomOverSampler
X,y,dev,_=setup()
external=pd.DataFrame(arff.loadarff(ROOT/'data'/'PhishingData.arff')[0]).apply(lambda c:c.str.decode('utf-8').astype(int))
# UCI 379 records 702 phishing, 548 legitimate and 103 suspicious. Exclude uncertain targets.
assert external.Result.value_counts().to_dict()=={-1:702,1:548,0:103}
external=external.loc[external.Result!=0].reset_index(drop=True)
easy=['SFH','SSLfinal_State','Request_URL','URL_of_Anchor','URL_Length']
hard=['web_traffic','age_of_domain']
features=easy+hard
A=X.iloc[dev][features].reset_index(drop=True)
r=y[dev]
B=external[features].copy()
s=(external.Result==-1).to_numpy(dtype=int)
assert A.isin([-1,0,1]).all().all() and B.isin([-1,0,1]).all().all()
# Equality on seven coarse signs does not identify an actual website.
novel=~pd.MultiIndex.from_frame(B).isin(pd.MultiIndex.from_frame(A))
print('Training',len(A),'external',len(B),'unseen signatures',novel.sum())
seen={}
for name,D,t in [('uci327',A,r),('uci379',B,s)]:
    seen[name+'_legitimate']=D[t==0].mean()
    seen[name+'_phishing']=D[t==1].mean()
pd.DataFrame(seen).rename_axis('feature').to_csv(E/'transfer_feature_means.csv')
tr,ty=attack_aware(A,r,easy,np.random.default_rng(SEED))
rows=[]
for name,m in [('PhishNet 7',stack().fit(A,r)),
               ('LEPD 7',TrustStack(easy,hard,SEED).fit(*RandomOverSampler(random_state=SEED).fit_resample(tr,ty)))]:
    scores=m.predict_proba(B)[:,1]
    for cohort,mask in [('All binary rows',np.ones(len(B),dtype=bool)),('Unseen feature patterns',novel)]:
        if len(np.unique(s[mask]))!=2: raise ValueError('Missing class in external subset')
        rows.append({'model':name,'cohort':cohort,'train':len(A),'features':len(features),'ambiguous_excluded':103,
                     **metrics(s[mask],scores[mask])})
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(E/'transfer_metrics.csv',index=False)
