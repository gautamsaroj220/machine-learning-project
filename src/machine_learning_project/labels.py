"""Per-subject label construction (classes from mu +/- sigma/2, min-max scores)."""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASS_NAMES = ["Low", "Medium", "High"]


def make_classes(scores: pd.Series, subjects: pd.Series) -> pd.Series:
    """Bin each subject's scores into 0/1/2 using that subject's mean and SD.

    Low < mu - sigma/2 <= Medium <= mu + sigma/2 < High. A subject with sigma=0
    gets all Medium. Computed over task-level questionnaire rows, not windows.
    """
    g = scores.groupby(subjects)
    mu = g.transform("mean")
    sd = g.transform("std").fillna(0.0)  # ddof=1; single-row subject -> 0
    out = np.where(scores < mu - sd / 2, 0, np.where(scores > mu + sd / 2, 2, 1))
    return pd.Series(out, index=scores.index, name=f"{scores.name}_class")


def minmax_per_subject(scores: pd.Series, subjects: pd.Series) -> pd.Series:
    """Rescale each subject's scores to [0, 1]; constant subjects map to 0.5."""
    g = scores.groupby(subjects)
    lo, hi = g.transform("min"), g.transform("max")
    rng = (hi - lo).replace(0, np.nan)
    return ((scores - lo) / rng).fillna(0.5).rename(f"{scores.name}_norm")
