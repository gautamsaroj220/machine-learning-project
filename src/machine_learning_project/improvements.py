"""WP4 building blocks: per-subject calibration and task-level data.

Calibration transforms (applied once, before LOSO) use only that subject's own
*unlabelled* features, which a robot could record at the start of a shift. The
held-out subject's labels are never used.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import schema
from .config import SEED
from .load import Dataset

CALIBRATIONS = ("global", "subject_z", "rest_ref")


def subject_zscore(X: pd.DataFrame, groups) -> pd.DataFrame:
    """z-score every feature within each subject (all of that subject's windows)."""
    g = X.groupby(np.asarray(groups))
    sd = g.transform("std").replace(0, np.nan)
    return (X - g.transform("mean")) / sd


def rest_reference(X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Express each window relative to the same subject's same-day rest.

    (x - mean of that subject's rest windows on that day) / that subject's SD
    over all their windows. A subject-day without rest falls back to the
    subject's overall mean.
    """
    ids = meta["ID"].to_numpy()
    key = pd.Series(meta["ID"].astype(str) + "|" + meta["Day"].astype(str), index=X.index)
    is_rest = (meta["Class"] == "rest").to_numpy()
    rest_mean = X[is_rest].groupby(key[is_rest].to_numpy()).mean()
    centre = rest_mean.reindex(key.to_numpy())
    centre.index = X.index
    centre = centre.fillna(X.groupby(ids).transform("mean"))
    sd = X.groupby(ids).transform("std").replace(0, np.nan)
    return (X - centre) / sd


def calibrate(ds: Dataset, how: str) -> Dataset:
    if how == "global":
        return ds
    if how == "subject_z":
        return replace(ds, X=subject_zscore(ds.X, ds.groups))
    if how == "rest_ref":
        return replace(ds, X=rest_reference(ds.X, ds.meta))
    raise ValueError(f"unknown calibration {how!r}; choose from {CALIBRATIONS}")


# Objective labels: the protocol condition, which needs no questionnaire.
CONDITIONS = {
    "rest": "rest",
    **dict.fromkeys(["stroopeasy", "stroophard", "n-back", "mat", "hanoi"], "cognitive"),
    "vr-plank": "VR plank",
    **dict.fromkeys(["manual-task", "cobot-task"], "disassembly"),
}  # meditation and vr-job-sim are left out (neither rest nor a stressor)
CONDITION_NAMES = ["rest", "cognitive", "VR plank", "disassembly"]
# Tasks whose self-reported stress rose over rest in the EDA (Wilcoxon, p < 0.001)
STRESSORS = ("stroophard", "n-back", "mat", "vr-plank")


def objective_targets(meta: pd.DataFrame) -> pd.DataFrame:
    """Condition code (0..3) and rest-vs-stressor (0/1); NaN where the task is out of scope."""
    cond = meta["Class"].map(CONDITIONS).map({n: i for i, n in enumerate(CONDITION_NAMES)})
    stress = np.where(meta["Class"] == "rest", 0,
                      np.where(meta["Class"].isin(STRESSORS), 1, np.nan))
    return pd.DataFrame({"condition": cond, "rest_vs_stressor": stress}, index=meta.index)


ANOMALY_METHODS = ("IsolationForest", "Mahalanobis")


def anomaly_scores(X_rest: pd.DataFrame, X_test: pd.DataFrame, method: str) -> np.ndarray:
    """Fit on rest only (no labels), return how unlike rest each test row is (higher = more anomalous)."""
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    A, B = prep.fit_transform(X_rest), prep.transform(X_test)
    if method == "IsolationForest":
        return -IsolationForest(n_estimators=300, random_state=SEED).fit(A).score_samples(B)
    if method == "Mahalanobis":
        return LedoitWolf().fit(A).mahalanobis(B)  # shrinkage: ~100 rest runs vs 342 features
    raise ValueError(method)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def within_person_shift(X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Per subject: mean over stressor runs minus mean over rest runs, for every feature.

    One row per subject who has both; subjects without rest or a stressor are dropped.
    """
    y = objective_targets(meta)["rest_vs_stressor"]
    means = X[y.notna()].groupby([meta.ID[y.notna()], y[y.notna()]]).mean()
    diff = means.xs(1.0, level=1) - means.xs(0.0, level=1)
    return diff.dropna(how="all")


def subset(ds: Dataset, mask) -> Dataset:
    mask = np.asarray(mask, dtype=bool)
    return Dataset(X=ds.X[mask].reset_index(drop=True), meta=ds.meta[mask].reset_index(drop=True))


def to_task_level(ds: Dataset) -> Dataset:
    """One row per task run (the unit that carries a label): mean of its windows."""
    tid = pd.Series(ds.task_ids, index=ds.X.index, name="task")
    X = ds.X.groupby(tid, sort=False).mean()
    g = ds.meta.groupby(tid, sort=False)
    meta = g.first().loc[X.index].assign(n_windows=g.size().loc[X.index].to_numpy())
    return Dataset(X=X.reset_index(drop=True),
                   meta=meta.reset_index(drop=True).drop(columns="Window"))


# ---------------------------------------------------------------- pipelines


def preprocess(columns, reducer: str = "none") -> ColumnTransformer:
    """Per-modality median-impute -> scale (-> PCA keeping 85% variance).

    Physio and EEG get separate branches, so PCA summarizes each sensor family
    on its own. Everything is refit inside each training fold.
    """
    branches = []
    for mod in ("physio", "eeg"):
        cols = schema.feature_columns(columns, mod)
        if not cols:
            continue
        steps = [SimpleImputer(strategy="median"), StandardScaler()]
        if reducer == "pca":
            steps.append(PCA(n_components=0.85, svd_solver="full", random_state=SEED))
        branches.append((mod, make_pipeline(*steps), cols))
    return ColumnTransformer(branches, remainder="drop")


def _mi(X, y):
    return mutual_info_classif(X, y, random_state=SEED)


def _tuned(pipe: Pipeline, grid: dict, scoring: str = "f1_macro") -> GridSearchCV:
    """Grid search with an inner 5-fold split *by subject*; run_loso passes the groups."""
    return GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=5), scoring=scoring, n_jobs=1)


def simple_models(columns) -> dict[str, Pipeline]:
    """Untuned reference pair used to compare calibration and unit-of-analysis choices."""
    return {
        "LogReg": Pipeline([("prep", preprocess(columns)), ("clf", LogisticRegression(
            max_iter=3000, class_weight="balanced"))]),
        "RandomForest": Pipeline([("prep", preprocess(columns)), ("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=1))]),
    }


def classifier_zoo(columns) -> dict[str, object]:
    """Tuned / regularized classifiers with their feature-reduction step."""
    P = partial(preprocess, columns)
    bal = "balanced"
    return {
        "LogReg L1/L2 (tuned)": _tuned(
            Pipeline([("prep", P()), ("clf", LogisticRegression(
                # weak L1 (C=1) needs >5000 saga iterations on some physio folds
                solver="saga", max_iter=20000, class_weight=bal, random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1.0], "clf__l1_ratio": [0.0, 1.0]}),  # pure L2 vs. pure L1
        "MI top-k + LogReg (tuned)": _tuned(
            Pipeline([("prep", P()), ("sel", SelectKBest(_mi)),
                      ("clf", LogisticRegression(max_iter=3000, class_weight=bal))]),
            {"sel__k": [10, 30, 60], "clf__C": [0.1, 1.0]}),
        "LDA (shrinkage)": Pipeline([("prep", P()), ("clf", LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto"))]),
        "PCA + GaussianNB": Pipeline([("prep", P("pca")), ("clf", GaussianNB())]),
        "PCA + KNN (tuned)": _tuned(
            Pipeline([("prep", P("pca")), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [5, 15, 31]}),
        "PCA + SVM-RBF (tuned)": _tuned(
            Pipeline([("prep", P("pca")), ("clf", SVC(
                kernel="rbf", class_weight=bal, probability=True, random_state=SEED))]),
            {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]}),
        "RandomForest (tuned)": _tuned(
            Pipeline([("prep", P()), ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=1))]),
            {"clf__max_features": ["sqrt", 0.2], "clf__min_samples_leaf": [1, 5]}),
        "ExtraTrees (tuned)": _tuned(
            Pipeline([("prep", P()), ("clf", ExtraTreesClassifier(
                n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=1))]),
            {"clf__max_features": ["sqrt", 0.2], "clf__min_samples_leaf": [1, 5]}),
        "HistGradBoost (tuned)": _tuned(
            Pipeline([("prep", P()), ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=150, class_weight=bal, random_state=SEED))]),
            {"clf__max_depth": [2, 4]}),
    }


def regressor_zoo(columns) -> dict[str, object]:
    """Regularized and tuned regressors for T3 (fixes the unregularized blow-up)."""
    P = partial(preprocess, columns)
    rmse = "neg_root_mean_squared_error"
    return {
        "Ridge (tuned)": _tuned(Pipeline([("prep", P()), ("reg", Ridge())]),
                                {"reg__alpha": [1.0, 10.0, 100.0, 1000.0]}, rmse),
        "ElasticNet (tuned)": _tuned(
            Pipeline([("prep", P()), ("reg", ElasticNet(max_iter=5000))]),
            {"reg__alpha": [0.01, 0.1], "reg__l1_ratio": [0.2, 0.8]}, rmse),
        "PCA + Ridge (tuned)": _tuned(Pipeline([("prep", P("pca")), ("reg", Ridge())]),
                                      {"reg__alpha": [1.0, 10.0, 100.0]}, rmse),
        "RandomForest (tuned)": _tuned(
            Pipeline([("prep", P()), ("reg", RandomForestRegressor(
                n_estimators=300, max_features=0.2, random_state=SEED, n_jobs=1))]),
            {"reg__min_samples_leaf": [5, 20]}, rmse),
    }
