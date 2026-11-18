import numpy as np
import pandas as pd

from machine_learning_project.labels import make_classes, minmax_per_subject


def test_make_classes_thresholds_per_subject():
    # subject A: mean 50, sd ~15.8 -> Low < 42.1, High > 57.9
    scores = pd.Series([30, 45, 50, 55, 70, 1, 1, 1], name="STAI")
    subj = pd.Series(["A"] * 5 + ["B"] * 3)
    out = make_classes(scores, subj)
    assert out.tolist()[:5] == [0, 1, 1, 1, 2]
    assert out.tolist()[5:] == [1, 1, 1]  # constant subject -> all Medium


def test_minmax_per_subject():
    scores = pd.Series([20, 40, 60, 5, 5], name="NASA", dtype=float)
    subj = pd.Series(["A", "A", "A", "B", "B"])
    out = minmax_per_subject(scores, subj)
    assert np.allclose(out[:3], [0, 0.5, 1])
    assert np.allclose(out[3:], 0.5)
