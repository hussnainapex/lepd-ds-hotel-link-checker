"""Interventional SHAP for the three meta-model inputs in the seed-0 P2 model."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models import TrustStack
from src.data import load_uci
from src.attacks import attack_aware

X, y, easy, hard = load_uci()
tr,te,ytr,_ = train_test_split(X,y,stratify=y,test_size=.2,random_state=0)
tr,te=tr.reset_index(drop=True),te.reset_index(drop=True)
augmented = attack_aware(tr,ytr,easy,np.random.default_rng(0))
m = TrustStack(easy,hard,0).fit(*RandomOverSampler(random_state=0).fit_resample(*augmented))

def inputs(frame):
    a=m.easy_model_.predict_proba(frame[easy])[:,1]
    b=m.hard_model_.predict_proba(frame[hard])[:,1]
    return m._meta_features(a,b)

bg=inputs(tr.sample(100,random_state=0))
ev=inputs(te.sample(300,random_state=0))
weights=m.meta_.coef_[0]
# Linear interventional SHAP in log-odds: beta_j times the distance from the background mean.
# The product is a third meta-feature. This is not a causal allocation to the raw inputs.
contrib = (ev-bg.mean(axis=0))*weights
bias = float(m.meta_.intercept_[0]+bg.mean(axis=0)@weights)
if not np.allclose(bias+contrib.sum(axis=1), m.meta_.decision_function(ev)):
    raise ValueError("Meta SHAP additivity check failed")
out=pd.DataFrame(dict(meta_input=["Easy log-odds","Hard log-odds","Product"],coefficient=weights,
                     mean_abs_shap_log_odds=np.abs(contrib).mean(axis=0)))
out.to_csv(ROOT/"results/shap_meta.csv",index=False)
print(out.to_string(index=False))
