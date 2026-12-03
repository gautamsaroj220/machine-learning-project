import numpy as np
import pandas as pd

from machine_learning_project.improvements import (
    ANOMALY_METHODS,
    anomaly_scores,
    holm,
    objective_targets,
    rest_reference,
    subject_zscore,
    subset,
    to_task_level,
    within_person_shift,
)
from machine_learning_project.load import Dataset


def _toy():
    meta = pd.DataFrame({
        "ID": [1, 1, 1, 1, 2, 2, 2, 2],
        "Class": ["rest", "rest", "mat", "mat", "rest", "rest", "mat", "mat"],
        "Repetition": [0] * 8,
        "Window": [0, 1, 0, 1, 0, 1, 0, 1],
        "Day": [1] * 8,
        "STAI_class": [0, 0, 2, 2, 0, 0, 2, 2],
    })
    # subject 2 has a +100 offset on everything
    X = pd.DataFrame({"hr": [60.0, 62, 70, 72, 160, 162, 170, 172]})
    return X, meta


def test_subject_zscore_removes_offset():
    X, meta = _toy()
    Z = subject_zscore(X, meta.ID)
    assert np.allclose(Z.hr[:4].to_numpy(), Z.hr[4:].to_numpy())
    assert np.allclose(Z.groupby(meta.ID).mean().hr, 0)


def test_rest_reference_centres_on_rest():
    X, meta = _toy()
    R = rest_reference(X, meta)
    assert np.allclose(R.hr[:4].to_numpy(), R.hr[4:].to_numpy())
    assert np.allclose(R[meta.Class == "rest"].groupby(meta.ID[meta.Class == "rest"]).mean().hr, 0)
    assert (R[meta.Class == "mat"].hr > 0).all()


def test_objective_targets():
    meta = pd.DataFrame({"Class": ["rest", "mat", "hanoi", "vr-plank", "cobot-task", "meditation"]})
    t = objective_targets(meta)
    assert t.condition.tolist()[:5] == [0, 1, 1, 2, 3] and np.isnan(t.condition.iloc[5])
    assert t.rest_vs_stressor.tolist()[:2] == [0, 1] and np.isnan(t.rest_vs_stressor.iloc[2])
    assert t.rest_vs_stressor.iloc[3] == 1 and np.isnan(t.rest_vs_stressor.iloc[4])


def test_anomaly_scores_rank_shifted_rows_higher():
    rng = np.random.default_rng(0)
    rest = pd.DataFrame(rng.normal(size=(80, 5)))
    test = pd.DataFrame(np.vstack([rng.normal(size=(20, 5)), rng.normal(3, 1, size=(20, 5))]))
    for method in ANOMALY_METHODS:
        sc = anomaly_scores(rest, test, method)
        assert sc[20:].mean() > sc[:20].mean()


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_within_person_shift_ignores_offsets():
    X, meta = _toy()  # +100 offset for subject 2, mat is +10 over rest for both
    d = within_person_shift(X, meta)
    assert d.index.tolist() == [1, 2] and np.allclose(d.hr, 10)


def test_subset_keeps_rows_aligned():
    X, meta = _toy()
    s = subset(Dataset(X=X, meta=meta), meta.Class == "mat")
    assert s.X.hr.tolist() == [70.0, 72, 170, 172] and (s.meta.Class == "mat").all()


def test_task_level_one_row_per_task():
    X, meta = _toy()
    T = to_task_level(Dataset(X=X, meta=meta))
    assert len(T.X) == 4 and len(T.meta) == 4
    assert T.X.hr.tolist() == [61.0, 71.0, 161.0, 171.0]
    assert T.meta.n_windows.tolist() == [2, 2, 2, 2]
    assert "Window" not in T.meta
