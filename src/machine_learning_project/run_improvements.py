"""WP4 experiments, run in stages. Each stage writes reports/tables/improve_<stage>.csv.

Stages
------
calibration  global vs. subject_z vs. rest_ref, window vs. task level, per modality
             (untuned reference models) -> picks the calibration and unit of analysis
models       tuned / regularized / reduced models (nested LOSO) on the chosen setup
regression   T3 with regularized regressors vs. the mean predictor
ablation     best model per target on each sensor alone
objective    protocol condition / rest-vs-stressor instead of self-report (milestone 1)
anomaly      label-free: detector fit on rest only, AUROC rest vs. stressor per subject
importance   which features shift from rest to stressor consistently within each person
"""

from __future__ import annotations

import builtins
import os
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import f1_score, roc_auc_score, root_mean_squared_error

from . import schema
from .config import SEED, TABLES_DIR
from .evaluation import bootstrap_ci, run_loso
from .improvements import (
    ANOMALY_METHODS,
    CALIBRATIONS,
    anomaly_scores,
    calibrate,
    classifier_zoo,
    holm,
    objective_targets,
    regressor_zoo,
    simple_models,
    subset,
    to_task_level,
    within_person_shift,
)
from .load import build_dataset

TARGETS = {
    "T1 stress": "STAI_class",
    "T2 load": "NASA_class",
    "T1b High vs not": "STAI_high",
}


def _data(modality: str, calibration: str, level: str):
    ds = calibrate(build_dataset(modality), calibration)
    if level == "task":
        ds = to_task_level(ds)
    ds.meta["STAI_high"] = (ds.meta["STAI_class"] == 2).astype(int)
    return ds


def _no_rest(res, primary: str) -> tuple[float, float]:
    """Score again without rest windows.

    rest_ref calibration centres each subject on their own rest, which makes
    rest windows trivially recognizable (and rest is mostly 'Low'). Excluding
    them shows whether the model reads stress during actual tasks.
    """
    oof = res.oof[~res.oof.task.str.contains("|rest|", regex=False)]
    metric = (lambda d: f1_score(d.y, d.pred, average="macro", zero_division=0)) if primary == "f1" \
        else (lambda d: root_mean_squared_error(d.y, d.pred))
    per_subject = oof.groupby("subject").apply(metric, include_groups=False)
    return float(per_subject.mean()), float(metric(oof))


def _row(res, primary: str, **keys) -> dict:
    ps = res.per_subject
    lo, hi = bootstrap_ci(ps[primary], seed=SEED)
    nr_mean, nr_pooled = _no_rest(res, primary)
    row = keys | {
        "mean": ps[primary].mean(), "sd": ps[primary].std(), "ci_lo": lo, "ci_hi": hi,
        "pooled": res.pooled[primary], "task_level": res.pooled.get(f"task_{primary}", np.nan),
        "mean_no_rest": nr_mean, "pooled_no_rest": nr_pooled,
    }
    if res.params:  # most common tuned setting across the 52 folds
        common, n = Counter(tuple(sorted(p.items())) for p in res.params).most_common(1)[0]
        row["best_params"] = f"{dict(common)} ({n}/{len(res.params)} folds)"
    return row


def _log(row: dict, t0: float) -> None:
    keys = [str(v) for k, v in row.items() if k not in
            {"mean", "sd", "ci_lo", "ci_hi", "pooled", "task_level", "best_params",
             "mean_no_rest", "pooled_no_rest"}]
    print(f"{' | '.join(keys):70s} mean={row['mean']:.3f} [{row['ci_lo']:.3f},{row['ci_hi']:.3f}] "
          f"pooled={row['pooled']:.3f} no-rest={row['mean_no_rest']:.3f} ({time.time() - t0:.0f}s)",
          flush=True)


def _save(rows, stage: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"improve_{stage}.csv", index=False)
    return df


def stage_calibration(modalities=("physio", "eeg", "fused")) -> pd.DataFrame:
    rows = []
    for modality in modalities:
        for calibration in CALIBRATIONS:
            for level in ("window", "task"):
                ds = _data(modality, calibration, level)
                for tname in ("T1 stress", "T2 load"):
                    y = ds.meta[TARGETS[tname]].to_numpy()
                    models = {"Stratified chance": DummyClassifier(strategy="stratified", random_state=SEED),
                              **simple_models(ds.X.columns)}
                    for mname, model in models.items():
                        t0 = time.time()
                        res = run_loso(model, ds.X, y, ds.groups, ds.task_ids)
                        row = _row(res, "f1", target=tname, modality=modality, calibration=calibration,
                                   level=level, model=mname)
                        rows.append(row)
                        _log(row, t0)
    return _save(rows, "calibration")


def stage_models(calibration: str, level: str, modalities=("physio", "fused")) -> pd.DataFrame:
    rows = []
    for modality in modalities:
        ds = _data(modality, calibration, level)
        for tname, target in TARGETS.items():
            y = ds.meta[target].to_numpy()
            models = {"Stratified chance": DummyClassifier(strategy="stratified", random_state=SEED),
                      **classifier_zoo(ds.X.columns)}
            for mname, model in models.items():
                t0 = time.time()
                res = run_loso(model, ds.X, y, ds.groups, ds.task_ids)
                row = _row(res, "f1", target=tname, modality=modality, calibration=calibration,
                           level=level, model=mname)
                rows.append(row)
                _log(row, t0)
    return _save(rows, "models")


def stage_regression(calibration: str, level: str, modalities=("physio", "fused")) -> pd.DataFrame:
    rows = []
    for modality in modalities:
        ds = _data(modality, calibration, level)
        for target in ("STAI_norm", "NASA_norm"):
            y = ds.meta[target].to_numpy()
            for mname, model in {"Mean predictor": DummyRegressor(), **regressor_zoo(ds.X.columns)}.items():
                t0 = time.time()
                res = run_loso(model, ds.X, y, ds.groups, ds.task_ids)
                row = _row(res, "rmse", target=target, modality=modality, calibration=calibration,
                           level=level, model=mname)
                rows.append(row)
                _log(row, t0)
    return _save(rows, "regression")


def stage_ablation(calibration: str, level: str, best: dict[str, str]) -> pd.DataFrame:
    """best maps target name -> model name from classifier_zoo."""
    rows = []
    full = _data("fused", calibration, level)  # same rows for every input group
    for inputs in ("ECG", "EDA", "EMG", "RESP", "eeg", "physio", "fused"):
        X = full.X[schema.feature_columns(full.X.columns, inputs)]
        for tname, mname in best.items():
            y = full.meta[TARGETS[tname]].to_numpy()
            model = classifier_zoo(X.columns)[mname]
            ds = full
            t0 = time.time()
            res = run_loso(model, X, y, ds.groups, ds.task_ids)
            row = _row(res, "f1", target=tname, inputs=inputs, n_features=X.shape[1], model=mname)
            rows.append(row)
            _log(row, t0)
    return _save(rows, "ablation")


def stage_objective(calibration: str, level: str, modalities=("physio", "fused")) -> pd.DataFrame:
    """Milestone 1: predict the protocol condition instead of self-reported stress.

    The targets come from the experiment schedule, so they carry no questionnaire noise.
    Untuned reference models, same calibration and LOSO as every other stage.
    """
    rows = []
    for modality in modalities:
        ds = _data(modality, calibration, level)
        targets = objective_targets(ds.meta)
        for tname in ("condition", "rest_vs_stressor"):
            keep = targets[tname].notna().to_numpy()
            sub = subset(ds, keep)
            y = targets[tname][keep].astype(int).to_numpy()
            models = {"Stratified chance": DummyClassifier(strategy="stratified", random_state=SEED),
                      **simple_models(sub.X.columns)}
            for mname, model in models.items():
                t0 = time.time()
                res = run_loso(model, sub.X, y, sub.groups, sub.task_ids)
                row = _row(res, "f1", target=tname, modality=modality, calibration=calibration,
                           level=level, model=mname, n_runs=len(y))
                rows.append(row)
                _log(row, t0)
                if mname == "RandomForest" and modality == "fused":
                    res.oof.to_csv(TABLES_DIR / f"improve_objective_oof_{tname}.csv", index=False)
    return _save(rows, "objective")


def stage_anomaly(calibration: str, level: str, modalities=("physio", "fused")) -> pd.DataFrame:
    """Label-free: learn what rest looks like, then flag stressors as anomalies.

    For each held-out subject, a detector is fit on the rest runs of the other
    51 subjects only, then scores that subject's rest and stressor runs.
    AUROC per subject (0.5 = chance) asks: are stressors ranked above rest?
    """
    rows, scores = [], []
    for modality in modalities:
        ds = _data(modality, calibration, level)
        y_all = objective_targets(ds.meta)["rest_vs_stressor"]
        keep = y_all.notna().to_numpy()
        sub, y = subset(ds, keep), y_all[keep].astype(int).to_numpy()
        groups = np.asarray(sub.groups)
        for method in ANOMALY_METHODS:
            t0, per_subject = time.time(), {}
            for s in np.unique(groups):
                train = (groups != s) & (y == 0)
                test = groups == s
                sc = anomaly_scores(sub.X[train], sub.X[test], method)
                if len(set(y[test])) == 2:
                    per_subject[s] = roc_auc_score(y[test], sc)
                scores.append(pd.DataFrame({"modality": modality, "method": method, "subject": s,
                                            "task": sub.meta.Class[test].to_numpy(), "y": y[test], "score": sc}))
            ps = pd.Series(per_subject)
            sc_m = pd.concat(scores[-len(np.unique(groups)):])
            lo, hi = bootstrap_ci(ps, seed=SEED)
            row = {"modality": modality, "method": method, "n_subjects": len(ps), "n_runs": len(y),
                   "mean": ps.mean(), "sd": ps.std(), "ci_lo": lo, "ci_hi": hi,
                   "pooled": roc_auc_score(sc_m.y, sc_m.score)}
            rows.append(row)
            print(f"{modality:7s} {method:16s} AUROC={row['mean']:.3f} [{lo:.3f},{hi:.3f}] "
                  f"pooled={row['pooled']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    pd.concat(scores).to_csv(TABLES_DIR / "improve_anomaly_scores.csv", index=False)
    return _save(rows, "anomaly")


def stage_importance(calibration: str, level: str) -> pd.DataFrame:
    """Most important features, judged within each person and without questionnaire labels.

    For every subject: stressor mean minus rest mean per feature (subject_z units).
    A feature matters if it shifts the same way in most people: median shift,
    share of people with a positive shift, Wilcoxon signed-rank test, Holm-corrected.
    """
    ds = _data("fused", calibration, level)
    shift = within_person_shift(ds.X, ds.meta)
    rows = []
    for col in shift.columns:
        d = shift[col].dropna()
        p = wilcoxon(d).pvalue if len(d) >= 10 and d.any() else np.nan
        rows.append({"feature": col, "sensor": schema.modality_of(col), "n_subjects": len(d),
                     "median_shift": d.median(), "q25": d.quantile(0.25), "q75": d.quantile(0.75),
                     "share_up": (d > 0).mean(), "p": p})
    df = pd.DataFrame(rows)
    ok = df.p.notna()
    df.loc[ok, "p_holm"] = holm(df.p[ok].to_numpy())
    df = df.sort_values("median_shift", key=abs, ascending=False).reset_index(drop=True)
    sig = df[df.p_holm < 0.05]
    print(f"{len(shift)} subjects, {len(df)} features, {len(sig)} significant after Holm")
    print(sig.groupby("sensor").size().sort_values(ascending=False).to_string())
    print(df.head(15)[["feature", "sensor", "median_shift", "share_up", "p_holm"]].round(4).to_string())
    return _save(df, "importance")


_QUIET = ("UserWarning", "RuntimeWarning", "FutureWarning")


def _silence_warnings() -> None:
    """Silence known-harmless warnings here *and* in joblib worker processes.

    filterwarnings only affects this process; LOSO folds run in loky workers,
    which inherit PYTHONWARNINGS from the environment instead. FutureWarning
    covers sklearn 1.9's SVC(probability=True) deprecation (still works until 1.11).
    """
    for name in _QUIET:
        warnings.filterwarnings("ignore", category=getattr(builtins, name))
    os.environ["PYTHONWARNINGS"] = ",".join(f"ignore::{name}" for name in _QUIET)


def run(stage: str, calibration: str = "rest_ref", level: str = "task", best: dict | None = None):
    _silence_warnings()
    if stage == "calibration":
        return stage_calibration()
    if stage == "models":
        return stage_models(calibration, level)
    if stage == "regression":
        return stage_regression(calibration, level)
    if stage == "ablation":
        return stage_ablation(calibration, level, best or {})
    if stage == "objective":
        return stage_objective(calibration, level)
    if stage == "anomaly":
        return stage_anomaly(calibration, level)
    if stage == "importance":
        return stage_importance(calibration, level)
    raise ValueError(stage)
