"""Leave-one-subject-out evaluation, task-level aggregation and bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone, is_classifier
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection._search import BaseSearchCV

LABELS = [0, 1, 2]


@dataclass
class LosoResult:
    per_subject: pd.DataFrame  # one row per held-out subject
    oof: pd.DataFrame  # out-of-fold predictions, one row per window
    pooled: dict  # metrics on all out-of-fold predictions together
    params: list = field(default_factory=list)  # best hyperparameters per fold (tuned models)


def _fit_predict(model, X, y, train, test, groups, labels):
    m = clone(model)
    if isinstance(m, BaseSearchCV):  # tune on the training subjects only, split by subject
        m.fit(X.iloc[train], y[train], groups=groups[train])
        params = m.best_params_
    else:
        m.fit(X.iloc[train], y[train])
        params = None
    pred = m.predict(X.iloc[test])
    proba = None
    if is_classifier(m) and hasattr(m, "predict_proba"):
        p = m.predict_proba(X.iloc[test])
        proba = np.zeros((len(test), len(labels)))
        for j, c in enumerate(m.classes_):  # a fold may lack a class
            proba[:, labels.index(c)] = p[:, j]
    return test, pred, proba, params


def clf_metrics(y, pred, labels=LABELS) -> dict:
    kw = {"labels": labels, "average": "macro", "zero_division": 0}
    return {
        "f1": f1_score(y, pred, **kw),
        "precision": precision_score(y, pred, **kw),
        "recall": recall_score(y, pred, **kw),
        "accuracy": float(np.mean(np.asarray(y) == np.asarray(pred))),
    }


def reg_metrics(y, pred) -> dict:
    return {
        "rmse": root_mean_squared_error(y, pred),
        "mae": mean_absolute_error(y, pred),
        "r2": r2_score(y, pred) if len(y) > 1 else np.nan,
    }


def task_level(oof: pd.DataFrame, classifier: bool) -> pd.DataFrame:
    """Aggregate windows to one prediction per task run.

    Classifiers: mean predicted probability, then argmax (majority vote when
    the model has no predict_proba). Regressors: mean prediction.
    """
    g = oof.groupby("task", sort=False)
    out = g.agg(subject=("subject", "first"), y=("y", "first"))
    if not classifier:
        out["pred"] = g["pred"].mean()
    elif "p0" in oof:  # columns p0..pK-1 follow the sorted labels 0..K-1
        pcols = [c for c in oof.columns if c[0] == "p" and c[1:].isdigit()]
        out["pred"] = g[pcols].mean().to_numpy().argmax(axis=1)
    else:
        out["pred"] = g["pred"].agg(lambda s: s.mode().iloc[0])
    return out.reset_index()


def run_loso(model, X: pd.DataFrame, y, groups, task_ids, n_jobs: int = -1) -> LosoResult:
    """Fit `model` once per held-out subject; every preprocessing step lives in the model."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    classifier = is_classifier(model)
    folds = list(LeaveOneGroupOut().split(X, y, groups))
    for train, test in folds:  # guard: no subject on both sides
        assert not set(groups[train]) & set(groups[test])

    labels = sorted(np.unique(y).tolist()) if classifier else []
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_predict)(model, X, y, tr, te, groups, labels) for tr, te in folds
    )
    pred = np.empty(len(y), dtype=float)
    proba = np.full((len(y), max(len(labels), 1)), np.nan)
    params = []
    for test, p, pr, best in results:
        pred[test] = p
        if pr is not None:
            proba[test] = pr
        if best is not None:
            params.append(best)

    oof = pd.DataFrame({"subject": groups, "task": task_ids, "y": y, "pred": pred})
    if classifier:
        oof["pred"] = oof["pred"].astype(int)
        if not np.isnan(proba).all():
            oof[[f"p{k}" for k in range(len(labels))]] = proba
    metric = partial(clf_metrics, labels=labels) if classifier else reg_metrics
    tasks = task_level(oof, classifier)

    rows = []
    for s, d in oof.groupby("subject"):
        t = tasks[tasks.subject == s]
        row = {"subject": s, "n_windows": len(d), "n_tasks": len(t)}
        row |= metric(d.y, d.pred)
        row |= {f"task_{k}": v for k, v in metric(t.y, t.pred).items()}
        rows.append(row)
    pooled = metric(oof.y, oof.pred) | {f"task_{k}": v for k, v in metric(tasks.y, tasks.pred).items()}
    return LosoResult(pd.DataFrame(rows), oof, pooled, params)


def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentile CI of the mean, resampling subjects with replacement."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def shuffle_within_subject(y, groups, seed: int = 42) -> np.ndarray:
    """Permute labels within each subject (keeps per-subject class balance)."""
    y = np.asarray(y).copy()
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        y[idx] = rng.permutation(y[idx])
    return y
