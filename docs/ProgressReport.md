# Project Progress Report Title:

**Decoding Stress and Cognitive Load in Human-Robot Collaboration from Multimodal Physiology: An End-to-End Machine Learning Pipeline**

CS 4347.001 Machine Learning, Fall 2026, Dr. Jelena Tešić.

## Team

- **Saroj Gautam (xey18)**, sole team member. Owns every work package: data engineering, exploratory data analysis, the leave-one-subject-out (LOSO) evaluation harness, baseline and improved models, and report writing. Current contributions are listed in [Teaming Strategy](#teaming-strategy).

## Project Abstract

The proposal was approved without requested changes, so this abstract keeps its scope. It is updated with what the data and experiments have shown so far.

Robots that work beside people need to know when a person is stressed or overloaded, but these states are normally measured with questionnaires after the work is done. This project builds a leakage-free scikit-learn pipeline that predicts self-reported **stress** (STAI-Y1) and **cognitive load** (NASA-TLX) from wearable physiology (ECG, EDA, respiration, EMG) and dry EEG. It uses the public **MultiPhysio-HRC** dataset: 52 labelled participants, 847 million raw signal values, cognitive tasks, a VR plank walk at height, and e-bike battery disassembly with and without a collaborative robot. Every model is scored on people it has never seen (LOSO, 52 folds, bootstrap confidence intervals over subjects).

Results so far:
- **Reproduction.** The baselines reproduce the dataset authors' published numbers (Random Forest stress F1 0.333 vs. 0.33 published).
- **Cognitive load is learnable.** Per-subject calibration, task-level aggregation, per-modality dimensionality reduction and nested hyperparameter tuning raise load F1 from **0.40 to 0.54** (chance 0.31). This meets the proposal's target of 0.50.
- **Stress is not learnable from these signals.** No model beats chance for stress, in the 3-class or the binary version. This holds across 10 model families, 3 calibrations and every sensor alone or combined, so it is reported as a finding rather than a failure.
- **Sensors complement each other.** Every peripheral sensor carries some load information on its own, and fusing all of them, plus EEG, works best.

## Problem Statement

**The problem.** Take the physiological signals recorded while a person does a task. From them, predict that person's self-reported state for the task:
- **T1:** stress class (Low / Medium / High), from STAI-Y1.
- **T2:** cognitive-load class (Low / Medium / High), from NASA-TLX.
- **T3:** regression of both scores, min-max normalized per subject.
- **T1b (new):** binary High vs. not-High stress. This is the task fallback from the proposal's mitigation plan.

Classes are defined per subject: Low below μ − σ/2, High above μ + σ/2, using that subject's own score mean μ and SD σ. Scoring is leave-one-subject-out, so a model is always tested on a person it has never seen.

**Why it matters.** A robot can be physically safe and still feel threatening. If it could read stress and workload from wearables in real time, it could slow down, keep more distance or hand back control. This project tests that perception step offline, and asks which sensors such a robot would actually need.

**What changed since the proposal.**
- **The unit of analysis is the task run, not the window.** There is one questionnaire per task, so the 2,819 sixty-second windows share only 791 labels. Window-level scores overstate the evidence. Averaging the windows of each task run into one row fixed this and also improved every model (see [Improvements](#improvements-and-other-methods-implementation)).
- **Between-person differences are as large as task effects.** Between-subject heart-rate SD is 7.7 bpm, close to the 8.4 bpm average swing across tasks within one person. Features must be calibrated per person before a model can compare people.
- **Stress labels are weakly tied to the task.** Stressful tasks do raise STAI on average, but the within-subject classes are noisy. Workload labels track the task far more consistently.
- **Numbers corrected from the proposal:**
  - 52 labelled participants, not 55. 42 did Day 2.
  - 342 usable features, not ≈ 338: 254 physio plus 88 EEG, after dropping constant columns.
  - The physio features use non-overlapping 60 s windows, not a 30 s step. EEG comes in 5 s windows and is averaged onto the 60 s grid.
- **The T3 benchmark is not comparable.** The published RMSE (0.19–0.20) appears to use a range-normalized target. On our per-subject min-max target, simply predicting the mean already scores RMSE ≈ 0.30, so T3 models are judged against the mean predictor instead.

**Success measures (status).**

| Measure | Target | Status |
|---|---|---|
| Reproduce published default RF | within ±0.05 F1 | **Met.** T1 physio pooled 0.333 vs. 0.33; T2 physio 0.402 vs. 0.39 |
| T2 load macro-F1 | ≥ 0.50 | **Met.** 0.541 [0.497, 0.583] |
| T1 stress macro-F1 | ≥ 0.45 | **Not met.** Best 0.348; every CI overlaps chance |
| T3 RMSE | ≤ 0.17 | **Not met.** Target not comparable (see above). NASA-TLX beats the mean predictor (0.279 vs. 0.311); STAI does not |
| Which sensors matter | clear answer | **Met.** See the sensor ablation |

## Dataset

### Description

MultiPhysio-HRC (Zenodo record 18668043, February 2026, CC BY 4.0). Bussolan et al., *Robotics* 14(12):184.

| Item | Value |
|---|---|
| Raw signals | **847,221,984 floats**: 919 session files, 52 subjects, 57.5 hours, 16 channels at 256 Hz (ECG, EDA, EMG, RESP, 12 EEG) |
| Participants with labels | 52; 42 also did Day 2 |
| Day 1 tasks | rest, Stroop (easy/hard), N-Back, mental arithmetic (MAT), Tower of Hanoi, guided breathing (meditation), VR plank walk, VR job simulation (8 subjects) |
| Day 2 tasks | rest; manual and cobot-assisted e-bike battery disassembly, up to 5 repetitions each |
| Physio features | 254 per 60 s window: HRV 72, EDA 132, EMG 16, respiration 34 |
| EEG features | 88 per 5 s window: band powers, ratios and entropies per channel |
| Modeling rows | 2,819 labelled windows, **791 labelled task runs** |
| Labels | STAI-Y1 (20–80) and NASA-TLX (0–100) after every task |

Facial, voice and text modalities are excluded, per the course rules.

**Joining labels to features** needed three fixes:
- a task-name map (for example `N-Back` → `n-back`);
- a repetition shift: label 1 matches feature repetition 0 for single-run tasks, and Day-2 rest is label 2 = feature 1;
- excluding 15 duplicated label keys that can't be matched to a recording. They still count toward each subject's μ and σ.

![Inventory](../reports/figures/01_inventory.png)

### Distributions, correlations, outliers and cleaning

**Label distributions** ([fig. 2](../reports/figures/02_label_distributions.png)). Classes are imbalanced *within* tasks: rest and meditation are mostly Low; N-Back, MAT and the plank are mostly High. Task identity alone carries much of the label, which is why the task-level evaluation and a task-aware error analysis matter.

**Manipulation check** ([fig. 3](../reports/figures/03_manipulation_check.png)). This is a "garbage in, garbage out" check: do the stressful tasks actually raise the scores? Each task was compared with the same subject's same-day rest (Wilcoxon signed-rank, Bonferroni-corrected).
- **STAI rises** for N-Back, MAT, Stroop-hard and the VR plank (p < 0.001), and Stroop-easy (p < 0.01).
- **No reliable STAI rise** for Hanoi, meditation, VR job-sim or manual/cobot work.
- **NASA-TLX rises** for every task except meditation and VR job-sim.

The labels are therefore meaningful, and workload responds to the tasks more consistently than stress does.

**Physiology follows the task** ([fig. 4](../reports/figures/04_raw_signals.png), [fig. 6](../reports/figures/06_physio_by_task.png)). The VR plank is the clearest physiological stressor: within-subject EDA level has median z = +0.83, and heart rate +0.37. Meditation sharply lowers the respiration feature.

**Per-subject offsets** ([fig. 8](../reports/figures/08_per_subject_hr.png)). Between-subject heart-rate SD (7.7 bpm) is about as large as the within-subject swing across tasks (8.4 bpm).

**Correlations** ([fig. 9a](../reports/figures/09a_corr_physio.png), [fig. 9b](../reports/figures/09b_corr_eeg.png)). 8.2% of physio feature pairs have |ρ| > 0.8. The many EDA and EMG variants are highly redundant.

**Missing values and outliers** ([fig. 5](../reports/figures/05_eeg_quality.png), [fig. 11](../reports/figures/11_missing_outliers.png)):
- Respiration features are missing in 13.7% of windows.
- 4.8% of subject × channel EEG cells look like poor electrode contact (robust |z| > 3 on log power). AF7, AF8, F4 and O2 are the worst channels.
- **5,002 EEG band-power values are physically impossible**: 3,804 negative (≈ −30) and 1,198 −∞. They are concentrated in subjects 1032 and 1067 and channels AF8, O2 and AF7.
- Heart-rate (RR-interval) features are checked against physiological bounds.

**Cleaning.** Impossible values (negative or infinite power, out-of-bounds HRV) are set to NaN as sensor errors and filled with a median imputer that is fit inside each training fold, so no test-subject information leaks into training. Labels are never imputed. Constant columns are dropped.

![Manipulation check](../reports/figures/03_manipulation_check.png)

### Insights that informed next steps

1. **Calibrate features per subject,** because between-person offsets rival task effects. This led to the subject-z and rest-reference calibrations.
2. **Score per task run,** because labels are per task. This led to task-level aggregation.
3. **Reduce redundancy** (8.2% highly correlated pairs, 342 features vs. 791 labels). This led to per-modality PCA, mutual-information selection, L1/L2 regularization and shrinkage LDA.
4. **Workload should be easier than stress,** because NASA-TLX tracks the tasks more consistently than STAI.

## Methodology

### Baseline method implementation

**Models** (scikit-learn, default hyperparameters, each a single `Pipeline` refit inside every LOSO fold):
- median imputer → `StandardScaler` → one of: `LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`;
- for T3, the regression counterparts plus `LinearRegression`;
- chance floors: `DummyClassifier` (majority and stratified) and a mean predictor.

Each model is run on three inputs (physio, EEG, fused) with two preprocessing variants:
- **global** scaling, the strict baseline;
- **per-subject min-max**, which reproduces the paper's setup.

**Metric.** Macro-F1 per held-out subject: mean ± SD, with a 95% bootstrap CI over subjects (2,000 resamples). Pooled out-of-fold F1 is also reported.

**Leakage control.** Random Forest trained on labels shuffled within each subject must fall to chance. A unit test asserts that no subject appears in both the training and test data of any fold.

**Results** (global scaling; best per row in bold):

| Task | Input | Stratified chance | LogReg | Random Forest | AdaBoost | Published |
|---|---|---|---|---|---|---|
| T1 stress | physio | 0.323 [0.305, 0.344] | 0.300 [0.270, 0.332] | 0.298 [0.266, 0.330], pooled **0.333** | 0.279 | 0.33 |
| T1 stress | EEG | 0.319 | 0.305, pooled **0.355** | 0.294 | 0.273 | 0.37 |
| T2 load | physio | 0.337 [0.318, 0.358] | 0.395 [0.359, 0.433] | **0.402 [0.367, 0.437]** | 0.368 | 0.39 |
| T2 load | fused | 0.330 | 0.389 | **0.403 [0.366, 0.442]** | 0.390 | n/a |

| T3 target (RMSE, lower is better) | Mean predictor | Random Forest | AdaBoost | Linear regression |
|---|---|---|---|---|
| STAI, physio | **0.305** | 0.319 | 0.315 | diverges (150) |
| NASA-TLX, physio | 0.295 | 0.296 | **0.293** | diverges (115) |

![Baseline per-subject F1](../reports/figures/12_per_subject_f1.png)

**Discussion: what the baselines reveal.**
- **The pipeline is correct.** Random Forest reproduces the published stress F1 (0.333 vs. 0.33) and load F1 (0.402 vs. 0.39). With labels shuffled, it falls to 0.24–0.28, so the evaluation does not leak. (Shuffled scores fall slightly *below* chance because holding out one subject tilts the training class mix away from that subject's own.)
- **Stress (T1) is at chance for every baseline.** Every CI overlaps the stratified-chance CI, matching the paper's near-chance result.
- **Workload (T2) is learnable from peripheral physiology** (0.40, clear of chance). EEG alone is not.
- **Regression is not learnable at baseline.** No model beats predicting the mean. Unregularized linear regression diverges (RMSE > 100) on 254 correlated features, a direct symptom of high dimensionality.
- **Wide per-subject spread** (SD ≈ 0.13) and the KNN-vs-dimensionality curve ([fig. 14](../reports/figures/14_knn_dimensionality.png)) both point to the same fixes: calibrate per subject and reduce dimensionality.

### Improvements and other methods implementation

All improvements run in a staged, reproducible runner (`uv run mlp improve {calibration, models, regression, ablation}`), still under 52-fold LOSO.

**1. Feature engineering: per-subject calibration** ([fig. 15](../reports/figures/15_calibration_comparison.png)). Two transforms use only the subject's own *unlabelled* features, which a robot could record at the start of a shift:
- **subject_z:** z-score each feature over all of that subject's windows.
- **rest_ref:** centre each feature on the same subject's same-day rest, then scale by the subject's SD.

**2. Unit of analysis: task-level aggregation.** Each task run's windows are averaged into one row (791 rows), matching the one-label-per-task structure.

Random Forest, T2 load, per-subject macro-F1 under each calibration:

| Input, level | global | subject_z | rest_ref | rest_ref, rest excluded |
|---|---|---|---|---|
| physio, window | 0.395 | 0.425 | 0.432 | 0.327 |
| physio, task | 0.464 | 0.496 | **0.549** | 0.411 |
| fused, task | 0.477 | **0.524** | 0.545 | 0.406 |

Task-level aggregation helps every model, and subject_z helps reliably. rest_ref looks best, but most of its gain is an artifact: centring on rest makes the rest runs themselves trivially recognizable. Once rest is excluded from scoring, rest_ref falls *below* subject_z (0.411 vs. 0.470 on physio-task). **subject_z at the task level was chosen** for all later stages.

**3. High-dimensionality mitigation** (all fit inside the training folds):
- **Per-modality PCA** at 85% explained variance, run separately for physio and EEG inside a `ColumnTransformer`. This reduces 254 physio features to 22 components and 88 EEG features to 20 ([fig. 16](../reports/figures/16_pca_scree.png)).
- **Mutual-information feature selection** (`SelectKBest`, k ∈ {10, 30, 60}).
- **L1/L2-regularized logistic regression** (saga solver), plus Ridge and ElasticNet for T3.
- **Shrinkage LDA** (automatic Ledoit-Wolf shrinkage).

![PCA scree](../reports/figures/16_pca_scree.png)

**4. Better-fit models and why.**
- **Tuned Random Forest and ExtraTrees** (bagging). Feature subsampling (`max_features`) decorrelates the trees, which suits many redundant features. A minimum leaf size limits overfitting to a few task runs.
- **HistGradientBoosting** (boosting). Shallow trees capture interactions between modalities.
- **RBF SVM on the PCA components** (a margin-based nonlinear model on a low-dimensional, decorrelated space).
- **Gaussian Naive Bayes and shrinkage LDA** (low-variance models suited to 791 labelled rows).
- **KNN on PCA components** (a distance-based reference).
- **Class imbalance:** `class_weight="balanced"` for logistic regression, SVM and the forests.

**5. Hyperparameter tuning** uses *nested* LOSO. Inside each outer fold, `GridSearchCV` with `GroupKFold(5)` over the training subjects picks the hyperparameters, so the held-out subject never influences the choice.

| Model | Grid | Most-chosen setting (T2 fused) |
|---|---|---|
| LogReg L1/L2 | C ∈ {0.01, 0.1, 1}, penalty L1 or L2 | C = 0.1, L1 (34/52 folds) |
| MI top-k + LogReg | k ∈ {10, 30, 60}, C ∈ {0.1, 1} | k = 60, C = 1 |
| PCA + KNN | k ∈ {5, 15, 31} | k = 15 |
| PCA + SVM-RBF | C ∈ {0.1, 1, 10}, γ ∈ {scale, 0.01} | C = 1, γ = scale (51/52 folds) |
| Random Forest / ExtraTrees | max_features ∈ {√p, 0.2}, min_samples_leaf ∈ {1, 5} | 0.2, leaf 1 (RF) |
| HistGradBoost | max_depth ∈ {2, 4} | depth 2 |
| Ridge / ElasticNet (T3) | α grids; l1_ratio ∈ {0.2, 0.8} | |

The validation curves ([fig. 17](../reports/figures/17_validation_curves.png)) show the classic gap. Training F1 climbs toward 1.0 with weaker regularization, while held-out F1 peaks early and then falls. For logistic regression the held-out peak is at the strongest L2 regularization tried (C = 10⁻³). For the SVM it is at C ≈ 0.2–1. The forest is fairly flat across leaf sizes.

![Validation curves](../reports/figures/17_validation_curves.png)

**Results** (subject_z, task level; per-subject macro-F1 with 95% CI; [fig. 18](../reports/figures/18_model_comparison.png)):

| Target | Chance | Baseline (best) | Best improved, physio | Best improved, fused |
|---|---|---|---|---|
| **T2 load** | 0.315 | 0.402 | 0.523, RF | **0.541 [0.497, 0.583], RF** |
| T1 stress | 0.322 | 0.300 | 0.344, MI + LogReg | 0.348 [0.308, 0.389], PCA + GNB |
| T1b High vs. not | 0.478 | n/a | 0.533, LogReg L1 | 0.541 [0.498, 0.582], PCA + GNB |

| T3 regression (RMSE) | Mean predictor | Best improved |
|---|---|---|
| NASA-TLX | 0.311 | **0.279** (Ridge, fused) |
| STAI | 0.306 | 0.301 (ElasticNet / RF, fused): no real gain |

Tuning stabilized linear regression (Ridge removes the divergence) and made NASA-TLX regression beat the mean predictor. For T2, seven of nine tuned models score 0.50–0.54, so the gain comes mostly from calibration and the unit of analysis, not from one lucky model. KNN is the clear loser (0.36), consistent with the dimensionality analysis.

![Model comparison](../reports/figures/18_model_comparison.png)

**Sensor ablation** ([fig. 20](../reports/figures/20_sensor_ablation.png)). The best model per target was run on each sensor group alone:

| Input (features) | T2 load, RF | T1 stress, GNB | T1b, GNB |
|---|---|---|---|
| ECG (72) | 0.421 | 0.325 | 0.504 |
| EDA (132) | 0.437 | 0.305 | 0.470 |
| EMG (16) | 0.413 | 0.315 | 0.480 |
| Respiration (34) | 0.433 | 0.315 | 0.491 |
| EEG (88) | 0.449 | 0.316 | 0.536 |
| All physio (254) | 0.513 | 0.328 | 0.522 |
| **Fused (342)** | **0.541** | 0.348 | 0.541 |
| Chance | 0.315 | 0.322 | 0.478 |

- **Load:** every single sensor beats chance (0.41–0.45), and combining them adds about 0.10. The sensors are complementary, not redundant.
- **Stress:** no sensor beats chance.
- **Top Random Forest features for load** ([fig. 21](../reports/figures/21_feature_importance.png)): EDA phasic peak count, skewness and rise time; EMG trapezius amplitude (MAV, wavelet MAV); and HRV nonlinearity measures (PIP, IALS).

![Sensor ablation](../reports/figures/20_sensor_ablation.png)

**Interpretation.** Cognitive load leaves a measurable physiological footprint that generalizes to new people once their baseline is removed. The footprint spans sympathetic arousal (EDA), muscle tension (EMG), cardiac and respiratory signals. Self-reported *stress* does not: even the binary version stays within chance. Per-task STAI changes are small and inconsistent outside a few tasks (see the manipulation check), so the class boundaries are mostly noise relative to the physiology.

**Plan until the December 1 presentation** (dated milestones in the [Mitigation Plan](#mitigation-plan)).
1. **T1 fallback with objective labels.** Predict the protocol condition (rest vs. cognitive task vs. VR plank vs. disassembly) instead of self-reported stress, as planned in the mitigation plan. This tests whether physiology tracks the *stressor* even when the self-report doesn't.
2. **T4 stretch: manual vs. cobot disassembly.** Train a binary classifier on Day 2 runs, and run a paired test of whether cobot work shifts EDA or heart rate.
3. **Ensembles:** a soft-voting or stacking ensemble of the top T2 models (RF, ExtraTrees, SVM, LogReg).
4. **Error analysis** per subject and per task for the best T2 model. [Fig. 19](../reports/figures/19_confusion_best.png) shows Low load is the hardest class: only 37% of Low runs are recalled, and 48% are predicted as Medium. Medium (69%) and High (63%) are recognized well.
5. **Final deliverables:** update the README (corrected counts, WP4 results), and write the final report and slides.

## Teaming Strategy

This is a solo project, so all work packages are owned and completed by one person. Work is tracked on the `wp4-improvements` branch, in small commits that each pass the test suite.

| Name | Contribution | Section(s) Authored / Tasks Completed |
|-----------------|---------------------------------------|---------------------------------------|
| Saroj Gautam (xey18) | **Data engineering:** resumable download with MD5 checks; loader joining features to labels (name map, repetition shift, EEG 5 s → 60 s aggregation); sensor-error cleaning; float count (847 M) | WP1: `download.py`, `load.py`, `schema.py`, `raw_signals.py` |
| Saroj Gautam | **EDA:** 12 figures covering inventory, labels, manipulation check, raw signals, EEG quality, per-subject offsets, correlations, missing values and outliers | WP2: `notebooks/01_eda.ipynb`, `eda.py`; Dataset section |
| Saroj Gautam | **Baselines:** LOSO harness with bootstrap CIs, task-level scoring and shuffled-label control; 6 models × 3 inputs × 2 scalings × 3 tasks; reproduction of the published numbers | WP3: `evaluation.py`, `baselines.py`, `notebooks/02_baselines.ipynb`; Baseline section |
| Saroj Gautam | **Improvements:** per-subject calibration, task-level aggregation, per-modality PCA, MI selection, nested-tuned 9-model zoo, regularized regression, sensor ablation | WP4: `improvements.py`, `run_improvements.py`, `notebooks/03_improvements.ipynb`; Improvements section |
| Saroj Gautam | **Reporting:** proposal, this progress report, README, unit tests | WP5: `docs/`, `README.md`, `tests/` |

## Mitigation Plan

**Milestones to project end.** The owner of every task is Saroj Gautam.

The final presentation is on **Tuesday, December 1, 2026**. Thanksgiving (November 26) is left free as a buffer.

| # | Milestone | Checkpoint | Definition of done |
|---|---|---|---|
| 1 | Objective-label fallback for T1 (protocol condition) | Sun, Nov 22 | LOSO table with CIs vs. chance |
| 2 | T4 manual vs. cobot classifier and paired test | Tue, Nov 24 | Classifier F1 with CI; Wilcoxon on EDA and heart rate |
| 3 | Voting/stacking ensemble for T2 | Wed, Nov 25 | Compared against the RF at 0.541 with CIs |
| 4 | Per-subject and per-task error analysis | Fri, Nov 27 | Figure and short discussion |
| 5 | README and figures refreshed; full rebuild from one command | Sat, Nov 28 | Clean `uv run` rebuild; tests pass |
| 6 | Presentation slides drafted from the committed results | Sun, Nov 29 | Complete slide deck |
| 7 | Rehearsal, final fixes, upload to Canvas | Mon, Nov 30 | All files uploaded |
| — | **Presentation** | **Tue, Dec 1** | Delivered |

**Keeping on schedule.**
- The full WP4 run takes about 2 hours on a laptop, so new experiments use small grids and run in the background while writing.
- Each milestone is committed as soon as it is done, so a working, submittable state always exists.

**What if I fail?** The core deliverable is already complete and committed:
- a reproduced baseline;
- improved models with confidence intervals;
- a sensor ablation;
- figures for every section.

Milestones 1–4 are additive. If any of them is not done by its checkpoint, the remaining ones are dropped in reverse order (4, 3, 2, then 1), so that slides start no later than Sunday, November 29. The presentation is then built from the existing results.

If the objective-label fallback (milestone 1) also stays at chance, that strengthens the main conclusion and is reported as such: a 60-second physiological snapshot cannot recover self-reported stress in this dataset, even though it can recover cognitive load.

If compute becomes a bottleneck, the fallbacks are:
- the fast models only (LDA, Gaussian NB, Ridge, logistic regression), which finish in seconds;
- the physio inputs only, which drop the EEG preprocessing.

---

### References

1. A. Bussolan, S. Baraldo, O. Avram, P. Urcola, L. Montesano, L. M. Gambardella, A. Valente. "MultiPhysio-HRC: A Multimodal Physiological Signals Dataset for Industrial Human-Robot Collaboration." *Robotics* 14(12):184 (2025). https://doi.org/10.3390/robotics14120184
2. MultiPhysio-HRC dataset, Zenodo record 18668043 (v1, Feb 17, 2026, CC BY 4.0): https://zenodo.org/records/18668043
3. CS 4347.001 practice notebooks: https://github.com/AI4TXST/CS4347.001/tree/main/practice
4. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12:2825–2830 (2011).
