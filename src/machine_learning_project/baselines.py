"""Baseline model factories. Every model is one Pipeline, refit inside each LOSO fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import SEED


def _prep():
    return [SimpleImputer(strategy="median"), StandardScaler()]


def classifiers() -> dict:
    return {
        "Majority": make_pipeline(*_prep(), DummyClassifier(strategy="most_frequent")),
        "Stratified": make_pipeline(*_prep(), DummyClassifier(strategy="stratified", random_state=SEED)),
        "LogReg": make_pipeline(*_prep(), LogisticRegression(max_iter=3000)),
        "DecisionTree": make_pipeline(*_prep(), DecisionTreeClassifier(random_state=SEED)),
        "KNN": make_pipeline(*_prep(), KNeighborsClassifier()),
        "RandomForest": make_pipeline(*_prep(), RandomForestClassifier(random_state=SEED)),
        "AdaBoost": make_pipeline(*_prep(), AdaBoostClassifier(random_state=SEED)),
    }


def regressors() -> dict:
    return {
        "Mean": make_pipeline(*_prep(), DummyRegressor()),
        "LinearReg": make_pipeline(*_prep(), LinearRegression()),
        "DecisionTree": make_pipeline(*_prep(), DecisionTreeRegressor(random_state=SEED)),
        "KNN": make_pipeline(*_prep(), KNeighborsRegressor()),
        "RandomForest": make_pipeline(*_prep(), RandomForestRegressor(random_state=SEED)),
        "AdaBoost": make_pipeline(*_prep(), AdaBoostRegressor(random_state=SEED)),
    }


def per_subject_minmax(X: pd.DataFrame, groups) -> pd.DataFrame:
    """Min-max scale every feature within each subject (the dataset paper's setup).

    Uses only that subject's own unlabelled features, never labels and never
    other subjects, so it is applied once before LOSO. It is transductive (the
    held-out subject's feature range is used), so results are reported separately.
    """
    g = X.groupby(np.asarray(groups))
    lo, hi = g.transform("min"), g.transform("max")
    return (X - lo) / (hi - lo).replace(0, np.nan)
