# Decoding Stress and Cognitive Load in Human-Robot Collaboration

CS 4347.001 Machine Learning, Fall 2026: Saroj Gautam. The proposal is in [docs/ProjectProposal.md](docs/ProjectProposal.md).

This project predicts per-subject stress (STAI-Y1) and workload (NASA-TLX) classes from wearable physiology and dry EEG in the MultiPhysio-HRC dataset ([Zenodo 18668043](https://zenodo.org/records/18668043)). Every score comes from leave-one-subject-out (LOSO) evaluation.

## Setup and reproduction

The data lives outside the repository, in `~/Developer/datasets/machine-learning-project`. Set `MULTIPHYSIO_HRC_DATA` to use a different folder.

```
uv sync
uv run mlp download
uv run mlp download --signals
uv run mlp float-count
uv run mlp baselines --task T1
uv run mlp baselines --task T2
uv run mlp baselines --task T3
uv run pytest
```

What each command does:
- `uv run mlp download`: fetches the features and metadata (~410 MB) and checks MD5s.
- `uv run mlp download --signals`: fetches the 15.3 GB raw signal zip.
- `uv run mlp float-count`: counts the floats in the raw signals (the >10 M requirement). Output goes to `reports/tables/float_count.json`.
- `uv run mlp baselines --task T1` (and T2, T3): runs the LOSO baseline grids. Output goes to `reports/tables/`.

Notebooks:
- `notebooks/01_eda.ipynb`: EDA. Saves figures to `reports/figures/`.
- `notebooks/02_baselines.ipynb`: baseline tables, per-subject spread, confusion matrices and the KNN-vs-dimensionality curve.

Rebuild a notebook with `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb`.

## Code layout (`src/machine_learning_project/`)

| Module | Purpose |
|---|---|
| `config.py` | Paths, seed, Zenodo checksums |
| `download.py` | Resumable download, MD5 check, safe unzip |
| `schema.py` | Key columns, task-name mapping, modality groups, physiological bounds |
| `labels.py` | Per-subject classes (μ ± σ/2) and per-subject min-max scores |
| `load.py` | Joins features to labels; aggregates 5 s EEG windows to the 60 s physio grid |
| `raw_signals.py` | Reads raw signals inside the zip; float count |
| `evaluation.py` | LOSO runner, task-level aggregation, bootstrap CIs, shuffled-label control |
| `baselines.py` | scikit-learn `Pipeline` factories; per-subject min-max (paper reproduction) |
| `run_baselines.py`, `cli.py` | Experiment grid and the `mlp` command |
| `eda.py` | One function per EDA figure |

## What the data actually looks like (differs from the proposal)

- **Size (>10 M-float requirement):** the raw signals hold **847,221,984 floats**: 919 session files from 52 subjects, 57.5 hours, with 16 channels at 256 Hz (ECG, EDA, EMG, RESP and 12 EEG). See `reports/tables/float_count.json` and `signal_inventory_raw.csv`. The `filtered` copies are also 256 Hz. The raw values are in device units with large offsets.
- **Participants:** 52 subjects have features and labels (not 55). 42 did Day 2. The task overview lists 58 IDs.
- **Features:**
  - **Physio:** 264 features on non-overlapping 60 s windows (HRV 74, EDA 137, EMG 16, respiration 37).
  - **EEG:** 88 features on 5 s windows. These are averaged in groups of 12 onto the 60 s grid.
  - **Fused:** 342 features once constant columns are dropped.
- **Size:** 2,819 labelled physio windows from 791 labelled task runs. The effective sample size is the number of task runs, not windows.
- **Tasks:** there is an extra Day‑1 task, `vr-job-sim`, done by 8 subjects.
- **Joining labels to features** needs a name map (for example `N-Back`→`n-back`) and a repetition shift (label 1 = feature 0 for single-run tasks).
  - Day‑2 rest is label 2 = feature 1.
  - 15 label keys are duplicated (mostly a second `meditation`) and can't be matched to a recording, so they are excluded from the join. They still count toward each subject's μ and σ.

## EDA highlights (`notebooks/01_eda.ipynb`)

- **Stressful tasks do raise scores (GIGO check 1 passes).**
  - **Stress (STAI) vs. same-day rest** (Wilcoxon signed-rank, Bonferroni-corrected): it rises for N‑Back, MAT, Stroop‑hard and the VR plank (p < 0.001), and Stroop‑easy (p < 0.01). Hanoi, meditation, VR job‑sim and manual/cobot work show no reliable rise.
  - **Workload (NASA‑TLX):** it rises for every task except meditation and VR job‑sim.
- **Physiology follows the task.**
  - **VR plank:** the clearest physiological stressor. Within-subject EDA level has median z = +0.83 and heart rate +0.37.
  - **Meditation:** sharply lowers the respiration feature.
- **The classes are not balanced within tasks.** Rest and meditation are mostly Low; N‑Back, MAT and the plank are mostly High. Task identity alone carries much of the label.
- **Between-subject offsets are as large as task effects.** Between-subject heart-rate SD is 7.7 bpm; mean within-subject across-task SD is 8.4 bpm. This supports per-subject standardization in WP4.
- **Data quality:**
  - **Redundancy:** 8.2% of physio feature pairs have |ρ| > 0.8.
  - **Missing values:** respiration features are missing in 13.7% of windows.
  - **EEG contact:** 4.8% of subject-channel cells look like poor contact (robust |z| > 3 on log power). AF7, AF8, F4 and O2 are the worst channels.
  - **Negative EEG power:** 3,804 band-power cells (0.15%) are negative, around −30 instead of a positive power. They are concentrated in subjects 1032 and 1067 and in channels AF8, O2 and AF7. Power can't be negative, so the loader sets them to NaN as sensor errors, and the fold-internal median imputer fills them.

## Baseline results (LOSO, 52 folds, global scaling)

The table reports macro-F1 per held-out subject (mean ± SD, with a 95% bootstrap CI over subjects) and pooled F1 over all out-of-fold windows.

| Task | Input | Stratified chance | LogReg | Random Forest | AdaBoost | Published |
|---|---|---|---|---|---|---|
| T1 stress | physio | 0.323 [0.305, 0.344] | 0.300 [0.270, 0.332] | 0.298 [0.266, 0.330], pooled 0.333 | 0.279 | 0.33 |
| T1 stress | EEG | 0.319 [0.296, 0.343] | 0.305 [0.279, 0.330], pooled 0.355 | 0.294 [0.271, 0.319] | 0.273 | 0.37 |
| T1 stress | fused | 0.319 | 0.298 | 0.287 [0.263, 0.312] | 0.292 | n/a |
| T2 load | physio | 0.337 [0.318, 0.358] | 0.395 [0.359, 0.433] | **0.402 [0.367, 0.437]**, pooled 0.434 | 0.368 | 0.39 |
| T2 load | EEG | 0.330 [0.308, 0.353] | 0.334 | 0.320 [0.284, 0.358] | 0.324 | 0.40 |
| T2 load | fused | 0.330 | 0.389 | **0.403 [0.366, 0.442]** | 0.390 | n/a |

T3 regression of per-subject min-max scores (RMSE per held-out subject; lower is better):

| Target | Input | Mean predictor | Random Forest | AdaBoost | KNN | Linear regression |
|---|---|---|---|---|---|---|
| STAI | physio | 0.305 [0.287, 0.323] | 0.319 | 0.315 | 0.349 | diverges (150) |
| STAI | fused | 0.304 | 0.306 | 0.307 | 0.345 | diverges (129) |
| NASA-TLX | physio | 0.295 [0.279, 0.311] | 0.296 | 0.293 | 0.320 | diverges (115) |
| NASA-TLX | fused | 0.295 | 0.294 | 0.288 | 0.329 | diverges (101) |

Full tables, including the per-subject min-max ("paper reproduction") variant and the decision tree and KNN, are in `reports/tables/baselines_T*.md`.

- **Reproduction passes.** The default Random Forest gets pooled F1 0.333 (physio, T1) against the published 0.33. On T2 physio it gets 0.402 per-subject against 0.39. The best EEG model on T1 gets pooled 0.355 against 0.37. One cell misses: T2 EEG with global scaling gets pooled 0.346 against the published 0.40. With the paper's per-subject min-max scaling it gets 0.370, which is within range. So the paper's EEG numbers likely depend on that per-subject scaling.
- **Stress (T1) is not learnable by any baseline.** Every CI overlaps stratified chance. This matches the paper's near-chance result, and per-subject min-max scaling doesn't change it.
- **Workload (T2) is learnable from peripheral physiology.** Random Forest and logistic regression clear chance with non-overlapping CIs. EEG alone does not.
- **The leakage check passes.** With labels shuffled within each subject, Random Forest falls to 0.24–0.28, below chance and never above it. The drop below 0.33 is expected under LOSO: holding out one subject tilts the training class mix away from that subject's own.
- **T3 regression: no baseline beats predicting the mean.** Every tree model's RMSE lies inside the mean predictor's CI. Unregularized linear regression diverges (RMSE > 100) on 254 correlated features, which motivates Ridge/Lasso. Our targets are min-max scaled per subject, so predicting the mean already gives RMSE ≈ 0.30. The published 0.20/0.19 matches a range-normalized target, where predicting the mean gives 0.15–0.22. Compare T3 models against the mean predictor, not the published number.

## Next (WP4)

Per-subject z-scoring against each subject's rest windows; per-modality PCA, LDA, RFE and mutual-information selection; tuned RF, gradient boosting, RBF SVM and regularized models. T1 should also be evaluated at the task level, and on the binary High vs. not-High fallback from the mitigation plan.
