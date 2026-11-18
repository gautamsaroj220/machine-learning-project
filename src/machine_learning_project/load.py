"""Load features and labels and assemble window-level modeling tables."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd

from . import schema
from .config import FEATURES_DIR, RAW_DIR
from .labels import make_classes, minmax_per_subject


@cache
def load_labels_raw() -> pd.DataFrame:
    return pd.read_csv(FEATURES_DIR / "labels.csv")


def load_labels() -> pd.DataFrame:
    """Task-level labels keyed like the feature files, with derived targets.

    Classes and normalized scores are computed per subject over *all* of that
    subject's questionnaire rows. Rows whose (ID, Class, Repetition) key is
    duplicated cannot be matched to a recording, so they are dropped afterwards.
    """
    lab = load_labels_raw().copy()
    lab["Class"] = lab["Class"].replace(schema.LABEL_CLASS_MAP)
    multi = lab["Class"].isin(schema.MULTI_REP_TASKS)
    lab.loc[~multi, "Repetition"] = lab.loc[~multi, "Repetition"] - 1
    lab["Day"] = np.where(
        multi | ((lab["Class"] == "rest") & (lab["Repetition"] >= 1)), 2, 1
    )

    for col in (schema.STAI, schema.NASA):
        lab[f"{col}_class"] = make_classes(lab[col], lab["ID"])
        lab[f"{col}_norm"] = minmax_per_subject(lab[col], lab["ID"])

    dup = lab.duplicated(schema.KEYS, keep=False)
    lab["ambiguous"] = dup
    return lab


@cache
def load_bio() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_DIR / "bio_features_60s.csv")
    for col, (lo, hi) in schema.BOUNDS.items():
        if col in df:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    return df.replace([np.inf, -np.inf], np.nan)


@cache
def load_eeg() -> pd.DataFrame:
    """EEG features with physically impossible values (negative power or ratio) set to NaN."""
    df = pd.read_csv(FEATURES_DIR / "eeg_features_5s.csv").replace([np.inf, -np.inf], np.nan)
    nonneg = [c for c in df.columns
              if c.startswith(schema.EEG_PREFIXES) and
              (c.endswith(schema.EEG_NONNEGATIVE) or c.startswith("ThF"))]
    df[nonneg] = df[nonneg].mask(df[nonneg] < 0)
    return df


def eeg_to_60s(eeg: pd.DataFrame) -> pd.DataFrame:
    """Average the 5 s EEG windows that fall inside each 60 s physio window.

    Both files use non-overlapping windows starting at the beginning of the
    recording, so EEG window k belongs to physio window k // 12. Only complete
    groups of 12 are kept.
    """
    eeg = eeg.copy()
    eeg["Window"] = eeg["Window"] // schema.EEG_PER_BIO
    feats = schema.feature_columns(eeg.columns, "eeg")
    g = eeg.groupby(schema.WINDOW_KEYS)
    out = g[feats].mean()
    out = out[g.size() == schema.EEG_PER_BIO]
    return out.reset_index()


@dataclass
class Dataset:
    X: pd.DataFrame  # features only
    meta: pd.DataFrame  # keys, Day, targets, subject info (same index as X)

    @property
    def groups(self) -> np.ndarray:
        return self.meta["ID"].to_numpy()

    @property
    def task_ids(self) -> np.ndarray:
        m = self.meta
        return (m["ID"].astype(str) + "|" + m["Class"] + "|" + m["Repetition"].astype(str)).to_numpy()


def build_dataset(modality: str = "physio") -> Dataset:
    """Window-level dataset for 'physio', 'eeg' or 'fused' (inner join on windows).

    Every modality uses the 60 s window grid, so all three share the same
    labelled units and the published per-input-group comparison is like for like.
    """
    bio = load_bio()
    if modality == "physio":
        win = bio
    else:
        eeg60 = eeg_to_60s(load_eeg())
        if modality == "eeg":
            win = bio[schema.WINDOW_KEYS].merge(eeg60, on=schema.WINDOW_KEYS)
        elif modality == "fused":
            win = bio.merge(eeg60, on=schema.WINDOW_KEYS)
        else:
            raise ValueError(modality)

    lab = load_labels()
    lab = lab[~lab["ambiguous"]].drop(columns="ambiguous")
    df = win.merge(lab, on=schema.KEYS, how="inner", validate="many_to_one")
    df = df.sort_values(schema.WINDOW_KEYS).reset_index(drop=True)

    feats = schema.feature_columns(df.columns, modality)
    X = df[feats].astype(float)
    # Drop features that are constant or entirely missing (carry no information).
    X = X.loc[:, X.notna().any() & (X.nunique() > 1)]
    meta = df.drop(columns=feats)
    return Dataset(X=X, meta=meta)


def load_task_overview() -> pd.DataFrame:
    ov = pd.read_csv(RAW_DIR / "participants_task_overview.csv", dtype={"ID": int})
    return ov.set_index("ID").eq("✓")
