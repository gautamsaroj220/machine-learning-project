"""WP4 building blocks: per-subject calibration and task-level data.

Calibration transforms (applied once, before LOSO) use only that subject's own
*unlabelled* features, which a robot could record at the start of a shift. The
held-out subject's labels are never used.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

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


def to_task_level(ds: Dataset) -> Dataset:
    """One row per task run (the unit that carries a label): mean of its windows."""
    tid = pd.Series(ds.task_ids, index=ds.X.index, name="task")
    X = ds.X.groupby(tid, sort=False).mean()
    g = ds.meta.groupby(tid, sort=False)
    meta = g.first().loc[X.index].assign(n_windows=g.size().loc[X.index].to_numpy())
    return Dataset(X=X.reset_index(drop=True),
                   meta=meta.reset_index(drop=True).drop(columns="Window"))
