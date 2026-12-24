"""Strict UCI protocol. Split before selecting features or hyperparameters."""
import numpy as np
import pandas as pd
from imblearn.pipeline import make_pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from .data import load_uci, ROOT
E = ROOT / 'results'
SEED = 731
def setup():
    X, y, _, _ = load_uci()
    good = ~X.duplicated(keep=False).to_numpy()
    # load_uci has already removed exact labelled duplicates, leaving only conflicting pairs.
    ids = np.flatnonzero(good)
    assert len(ids) == 5721 and not X.iloc[ids].duplicated().any()
    dev, test = train_test_split(ids, test_size=.2, stratify=y[ids], random_state=SEED)
    assert set(dev).isdisjoint(test) and len(dev) + len(test) == len(ids)
    assert pd.MultiIndex.from_frame(X.iloc[dev]).intersection(pd.MultiIndex.from_frame(X.iloc[test])).empty
    return X, y, dev, test

def stack(gb_n=100, gb_lr=.1, gb_depth=3, use_knn=True, knn_k=5, dt_depth=None, C=.0337):
    def pipeline(model):
        return make_pipeline(MinMaxScaler(), RandomOverSampler(random_state=SEED),model)
    learners = [('gb', pipeline(GradientBoostingClassifier(n_estimators=gb_n, learning_rate=gb_lr,
                    max_depth=gb_depth, random_state=SEED)))]
    if use_knn:
        learners.append(('knn', pipeline(KNeighborsClassifier(n_neighbors=knn_k))))
    learners.append(('dt',pipeline(DecisionTreeClassifier(max_depth=dt_depth, random_state=SEED))))
    return StackingClassifier(estimators=learners, final_estimator=LogisticRegression(
         C=C,solver='saga',max_iter=5000,random_state=SEED),
         cv=StratifiedKFold(3,shuffle=True,random_state=SEED),n_jobs=1)

def metrics(y, score, cutoff=.5):
    pred=score>=cutoff
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':len(y),'accuracy_%':100*accuracy_score(y,pred),'precision_%':100*precision_score(y,pred,zero_division=0),
        'recall_%':100*recall_score(y,pred,zero_division=0),'f1_phishing_%':100*f1_score(y,pred,zero_division=0),
        'false_alarm_%':100*fp/(tn+fp),'roc_auc':roc_auc_score(y,score),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
