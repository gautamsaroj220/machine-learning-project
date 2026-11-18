"""Run the baseline grid and write tables to reports/tables/."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .baselines import classifiers, per_subject_minmax, regressors
from .config import SEED, TABLES_DIR
from .evaluation import bootstrap_ci, run_loso, shuffle_within_subject
from .load import build_dataset

TASKS = {
    "T1": ("classification", "STAI_class"),
    "T2": ("classification", "NASA_class"),
    "T3": ("regression", ["STAI_norm", "NASA_norm"]),
}
PREPROC = {"global": "global scaling (strict)", "subject_minmax": "per-subject min-max (paper repro)"}


def _summarise(res, model, modality, prep, target, primary):
    ps = res.per_subject
    lo, hi = bootstrap_ci(ps[primary], seed=SEED)
    row = {
        "target": target, "modality": modality, "preproc": prep, "model": model,
        f"{primary}_mean": ps[primary].mean(), f"{primary}_sd": ps[primary].std(),
        f"{primary}_ci_lo": lo, f"{primary}_ci_hi": hi,
        f"task_{primary}_mean": ps[f"task_{primary}"].mean(),
    }
    row |= {f"pooled_{k}": v for k, v in res.pooled.items()}
    return row


def run(task: str = "T1", modalities=("physio", "eeg", "fused"), preprocs=("global", "subject_minmax")):
    kind, targets = TASKS[task]
    targets = [targets] if isinstance(targets, str) else targets
    models = classifiers() if kind == "classification" else regressors()
    primary = "f1" if kind == "classification" else "rmse"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    rows, per_subject = [], []
    for modality in modalities:
        ds = build_dataset(modality)
        for prep in preprocs:
            X = per_subject_minmax(ds.X, ds.groups) if prep == "subject_minmax" else ds.X
            for target in targets:
                y = ds.meta[target].to_numpy()
                runs = dict(models)
                if kind == "classification":  # sanity check: labels shuffled within subject
                    runs["RandomForest(shuffled y)"] = models["RandomForest"]
                for name, model in runs.items():
                    t0 = time.time()
                    yy = shuffle_within_subject(y, ds.groups, SEED) if "shuffled" in name else y
                    res = run_loso(model, X, yy, ds.groups, ds.task_ids)
                    rows.append(_summarise(res, name, modality, prep, target, primary))
                    per_subject.append(
                        res.per_subject.assign(target=target, modality=modality, preproc=prep, model=name)
                    )
                    print(
                        f"{task} {target:10s} {modality:6s} {prep:14s} {name:24s} "
                        f"{primary}={res.per_subject[primary].mean():.3f} "
                        f"pooled={res.pooled[primary]:.3f} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / f"baselines_{task}.csv", index=False)
    pd.concat(per_subject).to_csv(TABLES_DIR / f"baselines_{task}_per_subject.csv", index=False)
    (TABLES_DIR / f"baselines_{task}.md").write_text(_markdown(table, primary))
    return table


def _markdown(table: pd.DataFrame, primary: str) -> str:
    t = table.copy()
    fmt = lambda r: (
        f"{r[f'{primary}_mean']:.3f} ± {r[f'{primary}_sd']:.3f} "
        f"[{r[f'{primary}_ci_lo']:.3f}, {r[f'{primary}_ci_hi']:.3f}]"
    )
    t["per-subject " + primary] = t.apply(fmt, axis=1)
    t["task-level " + primary] = t[f"task_{primary}_mean"].map("{:.3f}".format)
    t["pooled " + primary] = t[f"pooled_{primary}"].map("{:.3f}".format)
    cols = ["target", "modality", "preproc", "model", "per-subject " + primary,
            "task-level " + primary, "pooled " + primary]
    return t[cols].to_markdown(index=False)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    run()
