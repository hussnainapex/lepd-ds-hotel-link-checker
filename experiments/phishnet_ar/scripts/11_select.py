"""Independent train-only Boruta selection. Keep the paper's named subset for a separate reference."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.validation import E,SEED,setup
from sklearn.ensemble import RandomForestClassifier
from boruta import BorutaPy
import pandas as pd
import numpy as np
X,y,dev,test=setup()
paper_excluded=['having_At_Symbol','port','Submitting_to_email','Redirect','RightClick','Iframe']
selector=BorutaPy(RandomForestClassifier(max_depth=5,n_jobs=1,class_weight='balanced',random_state=SEED),
    n_estimators=160,perc=100,alpha=.05,two_step=True,max_iter=60,random_state=SEED,verbose=1)
selector.fit(X.iloc[dev].to_numpy(copy=True),y[dev].copy())
out=pd.DataFrame({'feature':X.columns,'paper_subset':~X.columns.isin(paper_excluded),
    'confirmed':selector.support_,'tentative':selector.support_weak_,'ranking':selector.ranking_,
    'training_rows':len(dev),'test_rows_used':0,'iterations':len(selector.importance_history_)-1})
assert out.confirmed.any() and out.paper_subset.sum()==24 and len(out)==30
out.to_csv(E/'boruta_features.csv',index=False)
print(out.groupby(['paper_subset','confirmed']).size())
