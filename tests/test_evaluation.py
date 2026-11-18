import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from machine_learning_project.baselines import per_subject_minmax
from machine_learning_project.evaluation import (
    bootstrap_ci,
    run_loso,
    shuffle_within_subject,
)


def _synthetic(n_subj=8, n_per=30, offset=True, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_subj), n_per)
    y = rng.integers(0, 3, len(groups))
    x_signal = y + rng.normal(0, 0.3, len(y))
    shift = rng.normal(0, 20, n_subj)[groups] if offset else 0
    X = pd.DataFrame({"a": x_signal + shift, "b": rng.normal(size=len(y))})
    tasks = np.array([f"{g}|{i // 5}" for g, i in zip(groups, np.tile(np.arange(n_per), n_subj))])
    return X, y, groups, tasks


def test_loso_holds_out_each_subject_once():
    X, y, groups, tasks = _synthetic()
    res = run_loso(make_pipeline(StandardScaler(), DummyClassifier()), X, y, groups, tasks, n_jobs=1)
    assert sorted(res.per_subject.subject) == list(range(8))
    assert len(res.oof) == len(y)


def test_per_subject_scaling_removes_subject_offset():
    X, y, groups, tasks = _synthetic(offset=True)
    model = RandomForestClassifier(n_estimators=50, random_state=0)
    raw = run_loso(model, X, y, groups, tasks, n_jobs=1).per_subject.f1.mean()
    scaled = run_loso(model, per_subject_minmax(X, groups), y, groups, tasks, n_jobs=1).per_subject.f1.mean()
    assert scaled > 0.8 and scaled > raw + 0.2


def test_shuffled_labels_fall_to_chance():
    X, y, groups, tasks = _synthetic(offset=False)
    ys = shuffle_within_subject(y, groups)
    assert all(np.bincount(ys[groups == g], minlength=3).tolist()
               == np.bincount(y[groups == g], minlength=3).tolist() for g in np.unique(groups))
    f1 = run_loso(RandomForestClassifier(n_estimators=50, random_state=0), X, ys, groups, tasks,
                  n_jobs=1).pooled["f1"]
    assert f1 < 0.45


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(1).normal(0.4, 0.05, 50)
    lo, hi = bootstrap_ci(v)
    assert lo < v.mean() < hi
