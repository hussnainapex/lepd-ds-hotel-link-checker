"""Disguise attack and attack-aware training.

Attack ('page clone'): a phisher copies the easy-to-fake part of a real legitimate site onto their phishing
site. We simulate it by giving each phishing test row the easy-to-fake values of a randomly chosen
legitimate site from the TRAINING set (so no test information leaks into the attack).
  partial attack: each easy-to-fake feature is copied with probability 0.5
  full attack:    all easy-to-fake features are copied
Hard-to-fake features stay as they are.
"""
import numpy as np
import pandas as pd


def disguise(X, easy, donors, rng, p=1.0):
    X = X.copy().reset_index(drop=True)
    d = donors.sample(len(X), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    mask = rng.random((len(X), len(easy))) < p
    for j, c in enumerate(easy):
        X.loc[mask[:, j], c] = d.loc[mask[:, j], c].values
    return X


def attack_aware(X, y, easy, rng, copies=2, p=0.5):
    """Attack-aware training: add copies of the training rows (BOTH classes) with random easy-to-fake
    features replaced by those of a random legitimate site. Because legitimate rows get the same treatment,
    the model cannot learn 'looks perfectly clean = phishing'; it has to lean on the hard-to-fake features."""
    donors = X[y == 0]
    parts, ys = [X.reset_index(drop=True)], [y]
    for _ in range(copies):
        parts.append(disguise(X, easy, donors, rng, p))
        ys.append(y)
    return pd.concat(parts, ignore_index=True), np.concatenate(ys)
