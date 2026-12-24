"""Regression tests for the training split and scoring conventions."""
import numpy as np
import pandas as pd
from experiments.phishnet_ar.src.validation import setup, stack, metrics
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import MinMaxScaler

def test_reserved_size_and_balance():
    X,y,d,t=setup()
    assert (len(d),len(t))==(4576,1145)
    assert abs(y[d].mean()-y[t].mean()) < .002

def test_split_has_no_duplicate_inputs():
    X,y,d,t=setup()
    assert not np.intersect1d(d,t).size
    hashes=pd.util.hash_pandas_object(X,index=False)
    assert not np.intersect1d(hashes.iloc[d],hashes.iloc[t]).size

def test_resampling_is_inside_each_stacking_fold():
    for name,learner in stack().estimators:
        assert isinstance(learner.steps[0][1],MinMaxScaler)
        assert isinstance(learner.steps[1][1],RandomOverSampler)
        assert not hasattr(learner.steps[1][1],"sample_indices_")

def test_tuned_learners_follow_configuration():
    m=stack(gb_n=75,use_knn=False,C=.7)
    assert [n for n,_ in m.estimators]==['gb','dt']
    assert m.estimators[0][1].steps[-1][1].n_estimators==75
    assert m.final_estimator.C==.7

def test_positive_class_and_cutoff():
    r=metrics(np.array([0,0,1,1,1]),np.array([.1,.5,.4,.9,.99]))
    assert [r[k] for k in ['tn','fp','fn','tp']]==[1,1,1,2]
    assert r['accuracy_%']==60 and r['false_alarm_%']==50
