# Decoding Stress and Cognitive Load in Human-Robot Collaboration from Multimodal Physiology

**Final project report.** CS 4347.001 Machine Learning, Fall 2026, Dr. Jelena Tešić.

Supporting files:
- [Presentation slides](docs/Presentation.pdf), also available as a notebook: [notebooks/05_presentation.ipynb](notebooks/05_presentation.ipynb).
- [Project proposal](docs/ProjectProposal.md) and [progress report](docs/ProgressReport.md).
- [How to reproduce every number](#appendix-reproducing-the-results).

## 1. Title & Team Information

**Decoding Stress and Cognitive Load in Human-Robot Collaboration from Multimodal Physiology: An End-to-End Machine Learning Pipeline**

| Name | NetID | Role |
|---|---|---|
| Saroj Gautam | xey18 | Sole team member. Owns every work package: data engineering, EDA, the evaluation harness, baseline and improved models, the reformulated tasks, the slides and the reports |

## 2. Abstract

Robots that work beside people should know when a person is stressed or overloaded. Today these states are measured with questionnaires after the work is done. This project builds a leakage-free scikit-learn pipeline that predicts them from wearable physiology (ECG, EDA, respiration, EMG) and dry EEG. It uses the public MultiPhysio-HRC dataset: 52 participants, 847 million raw signal values, cognitive tasks, a VR plank walk at height, and e-bike battery disassembly with and without a collaborative robot. Every model is tested on people it has never seen (leave-one-subject-out, 52 folds), with bootstrap confidence intervals over people.

**Results.**
- **Cognitive workload is learnable.** Per-person calibration, one row per task run and nested tuning raise the workload macro-F1 from 0.40 to **0.54** (chance 0.32).
- **Self-reported stress is not learnable.** It stays at chance (best 0.35 vs. 0.32) for 10 model families, 3 calibrations and every sensor.

**Instructor feedback and how this report answers it.** The proposal was approved as written. The progress-report feedback asked:

> "Why PCA? Why Linear Regression? How do you plan to improve this? Results are pretty bad. Can you reformulate the task to most important feature or anomaly detection?"

[Section 5.3](#53-responding-to-the-feedback) answers each question directly. The short answer is that we did reformulate the task, in three ways, and none of them uses a questionnaire label:
1. **Predict the experimental condition** (rest, cognitive task, VR plank, disassembly). Macro-F1 is **0.70**, against 0.31 chance.
2. **Anomaly detection.** A detector trained only on other people's *rest* flags a new person's stressor runs with AUROC **0.82**, against 0.5 chance.
3. **The most important features within each person.** 25 of 342 features shift the same way in most people under stress; skin conductance leads.

The physiology clearly responds to stress. The bottleneck is the self-report label, not the sensors or the models.

**Why this project.** Cobots are moving out of cages and onto shared workbenches. Physical safety is well studied, but a robot can be safe and still stressful to work with. MultiPhysio-HRC is the only public dataset with physiology recorded during real work with a cobot. That makes it possible to ask which sensors a robot would actually need to notice when its co-worker is struggling.

## 3. Problem Statement

**Original tasks** (from the proposal). Given the physiology recorded during one task run, predict that person's self-report for the run:
- **T1:** stress class Low / Medium / High, from STAI-Y1 (20–80).
- **T2:** workload class Low / Medium / High, from NASA-TLX (0–100).
- **T3:** both scores as regression, min-max normalized per person.

Classes are relative to each person: Low is below μ − σ/2 and High is above μ + σ/2, using that person's own mean μ and SD σ. Every score comes from leave-one-subject-out (LOSO) evaluation, so the model has never seen the test person.

**Reformulated tasks** (added after the progress-report feedback). None of them needs a questionnaire:
- **T5 condition:** rest / cognitive / VR plank / disassembly, taken from the experiment schedule.
- **T6 anomaly:** learn what rest looks like, then flag stressor runs as anomalies. Scored with AUROC, rest vs. the four tasks that raised STAI most (Stroop-hard, N-Back, mental arithmetic, VR plank).
- **T7 feature importance:** which features change from rest to stressor consistently *within* people.

**How the understanding evolved.**
- **The task run is the real sample, not the minute.** There is one questionnaire per task, so 2,819 sixty-second windows share only 791 labels. Window-level scores overstate the evidence. Averaging each run's windows into one row fixed this and improved every model.
- **People differ as much as tasks do.** The heart-rate SD between people is 7.7 bpm; the average swing across tasks within one person is 8.4 bpm. Features must be calibrated per person.
- **The stress labels barely follow the tasks.** The workload labels do. This turned out to be the main finding, and it is why the task was reformulated.
- **Counts corrected from the proposal:**
  - 52 labelled participants, not 55; 42 of them did Day 2.
  - 342 features: 254 physio plus 88 EEG.
  - Physio windows are 60 s with no overlap. EEG comes in 5 s windows and is averaged onto the 60 s grid.

**Success measures.**

| Measure | Target | Result |
|---|---|---|
| Reproduce the published default Random Forest | within ±0.05 F1 | **Met.** Stress 0.333 vs. 0.33; workload 0.402 vs. 0.39 |
| T2 workload macro-F1 | ≥ 0.50 | **Met.** 0.541 [0.497, 0.583] |
| T1 stress macro-F1 | ≥ 0.45 | **Not met.** Best 0.348; every CI overlaps chance |
| T3 regression | beat the mean predictor | Workload only: Ridge RMSE 0.279 vs. 0.311 |
| Which sensors matter | a clear answer | **Met.** Sensor ablation (§6) and within-person importance (§5.2) |
| Label-free reformulation (feedback) | clearly above chance | **Met.** Condition 0.70 vs. 0.31; anomaly AUROC 0.82 vs. 0.5 |

## 4. Dataset Exploration

### 4.1 Description

MultiPhysio-HRC: Zenodo record 18668043 (February 2026, CC BY 4.0), from Bussolan et al., *Robotics* 14(12):184.

| Item | Value |
|---|---|
| Raw signals | **847,221,984 floats**: 919 session files, 52 people, 57.5 hours, 16 channels at 256 Hz (ECG, EDA, EMG, respiration, 12 EEG) |
| Day 1 | rest, Stroop (easy/hard), N-Back, mental arithmetic, Tower of Hanoi, guided breathing, VR plank walk at height, VR job simulation (8 people) |
| Day 2 | rest; e-bike battery disassembly, manual and with a cobot, up to 5 runs each |
| Features | 254 physio features per 60 s window (HRV 72, EDA 132, EMG 16, respiration 34); 88 EEG features per 5 s window |
| Modelling rows | 2,819 labelled windows → **791 labelled task runs** (790 with EEG) |
| Labels | STAI-Y1 and NASA-TLX after every task |

Facial, voice and text modalities are excluded, per the course rules.

![Inventory](reports/figures/01_inventory.png)

**Challenges.**
- **One label per task run.** This caps the effective sample size at 791.
- **Class imbalance within tasks.** Rest and meditation are mostly Low; N-Back, mental arithmetic and the plank are mostly High.
- **Missing values.** Respiration features are missing in 13.7% of windows.
- **Sensor errors.** There are 5,002 physically impossible EEG band powers: 3,804 negative and 1,198 −∞. 4.8% of person × channel EEG cells show poor contact.
- **Large differences between people** (see 4.2).
- **Joining labels to features** needed a task-name map and a repetition off-by-one fix. 15 duplicated label keys can't be matched to any recording and are excluded.

### 4.2 Statistical summaries, visualizations and observations

**Manipulation check: do the tasks change the labels?** Each task score is compared with the same person's same-day rest, using a Wilcoxon signed-rank test with Bonferroni correction.
- **STAI rises** only for N-Back, mental arithmetic, Stroop-hard and the VR plank (p < 0.001), and for Stroop-easy (p < 0.01).
- **NASA-TLX rises** for every task except meditation and VR job-sim.
- So the workload labels follow the tasks, and the stress labels barely do.

![Manipulation check](reports/figures/03_manipulation_check.png)

**The physiology follows the task.** The VR plank is the clearest physical stressor: the within-person EDA level has median z = +0.83, and heart rate +0.37. Meditation sharply lowers the respiration feature ([fig. 4](reports/figures/04_raw_signals.png), [fig. 6](reports/figures/06_physio_by_task.png)).

**Differences between people rival the task effects.** The heart-rate SD between people is 7.7 bpm, against an 8.4 bpm swing across tasks within one person ([fig. 8](reports/figures/08_per_subject_hr.png)).

**The features are redundant.** 8.2% of physio feature pairs have |ρ| > 0.8 ([fig. 9a](reports/figures/09a_corr_physio.png)), and there are 342 features for only 791 labels.

![Per-person heart rate](reports/figures/08_per_subject_hr.png)

**Cleaning.** Impossible values (negative or infinite EEG power, out-of-range heart rate) are set to missing. A median imputer fills them, fitted inside each training fold, so nothing about the test person leaks into training. Labels are never imputed, and constant columns are dropped.

### 4.3 How the EDA guided model choices

1. **Large differences between people** → calibrate the features per person (subject_z).
2. **One label per task run** → one row per task run (task-level aggregation).
3. **Redundant features and few labels** → PCA, mutual-information selection, L1/L2 regularization and shrinkage LDA, all compared against plain models.
4. **The stress labels barely follow the tasks** → expect stress to be hard; test objective labels and label-free methods.

## 5. Methodology

### 5.1 Baseline Approach

**Evaluation**, the same for every experiment in this report:
- **Leave-one-subject-out (LOSO):** train on 51 people, test on the held-out one, and repeat 52 times. A unit test asserts that no person is ever in both training and test.
- **Everything is fitted inside the training folds:** imputer, scaler, PCA, feature selection and tuning.
- **Metric:** macro-F1 per held-out person, with a 95% bootstrap CI over people (2,000 resamples). Results are compared with a *stratified chance* classifier, not with 0.
- **Leakage control:** with labels shuffled within each person, the Random Forest falls to 0.24–0.28, as expected.

**Models.** All use scikit-learn with default settings, as one `Pipeline` (median imputer → `StandardScaler` → model):
- Classifiers: logistic regression, decision tree, KNN, Random Forest, AdaBoost.
- For T3, their regression counterparts plus `LinearRegression`.
- The chance floors: `DummyClassifier` and the mean predictor.

**Inputs:** physio, EEG and fused, each with global scaling and with the paper's per-person min-max scaling.

**Baseline results** (global scaling, one row per minute):

| Task | Input | Stratified chance | LogReg | Random Forest | Published |
|---|---|---|---|---|---|
| T1 stress | physio | 0.323 [0.305, 0.344] | 0.300 | 0.298, pooled **0.333** | 0.33 |
| T2 workload | physio | 0.337 [0.318, 0.358] | 0.395 | **0.402 [0.367, 0.437]** | 0.39 |
| T2 workload | fused | 0.330 | 0.389 | **0.403 [0.366, 0.442]** | n/a |

| T3 regression (RMSE, physio) | Mean predictor | Random Forest | Linear regression |
|---|---|---|---|
| STAI | **0.305** | 0.319 | diverges (150) |
| NASA-TLX | 0.295 | 0.296 | diverges (115) |

**Interpretation.**
- **The pipeline matches the paper.** Both published numbers are reproduced within ±0.05.
- **Stress is at chance for every baseline.**
- **Workload is learnable,** but only weakly.
- **No regressor beats predicting the mean.** Plain linear regression diverges, because 254 correlated features make its least-squares solution unstable.

![Baseline per-person F1](reports/figures/12_per_subject_f1.png)

### 5.2 Improved Methods

All of these run in a staged runner, `uv run mlp improve <stage>`, still under 52-fold LOSO.

**Feature engineering: per-person calibration.** Two transforms use only a person's own *unlabelled* features, which a robot could record at the start of a shift:
- **subject_z:** z-score each feature over all of that person's windows.
- **rest_ref:** centre each feature on the person's own rest.

rest_ref scored highest, but most of that gain came from recognising rest itself. With rest excluded from scoring, it fell below subject_z (0.411 vs. 0.470), so **subject_z was chosen** ([fig. 15](reports/figures/15_calibration_comparison.png)).

**Unit of analysis.** One row per task run (791 rows) matches the one-label-per-task structure. This helped every model.

**High dimensionality.** All of these are fitted inside the folds:
- **Per-sensor PCA** at 85% variance: 254 physio features become 22 components, and 88 EEG features become 20 ([fig. 16](reports/figures/16_pca_scree.png)).
- **Mutual-information top-k selection.**
- **L1/L2 logistic regression;** Ridge and ElasticNet for regression.
- **Shrinkage LDA.**

**Tuned models.** Nine families, each chosen for a reason:
- **Random Forest and ExtraTrees:** feature subsampling suits redundant features.
- **HistGradientBoosting:** captures interactions between sensors.
- **RBF SVM on PCA components:** a nonlinear model on a small, decorrelated space.
- **Gaussian NB and shrinkage LDA:** low-variance models for a small dataset.
- **KNN:** a distance-based reference.

Class imbalance is handled with `class_weight="balanced"`. Hyperparameters are chosen by **nested** cross-validation: `GridSearchCV` with `GroupKFold(5)` over the training people only, inside every outer LOSO fold. The validation curves ([fig. 17](reports/figures/17_validation_curves.png)) show the expected overfitting gap. Logistic regression does best with strong L2 regularization; the SVM peaks at C ≈ 0.2–1.

**Comparative analysis: baseline vs. improved.** On workload, the improvements raise the macro-F1 from 0.40 to 0.54 (§6, [fig. 25](reports/figures/25_before_after.png)). The data preparation did most of the work:

| Change | Gain in workload F1 |
|---|---|
| One row per task run | +0.08 |
| Per-person z-score | +0.05 |
| Nested tuning | +0.02 |

The model family mattered little: seven of the nine tuned models land between 0.50 and 0.54. On stress, the same improvements move the score from 0.27 up to chance level (0.35 vs. 0.32), but no further. That gap is what motivated the reformulated tasks below.

**Reformulated tasks (after the feedback).** These use the same subject_z, task-level rows and LOSO setup:
- **T5 objective labels:** predict the condition from the experiment schedule, with logistic regression and Random Forest ([notebook 04](notebooks/04_objective_labels.ipynb)).
- **T6 anomaly detection:** for each held-out person, fit a detector on the **rest runs of the other 51 people only**. It then scores how unlike rest each of the held-out person's runs looks. Two detectors are used:
  - **Isolation Forest:** isolates unusual points with random splits; points that are easy to isolate are anomalous.
  - **Mahalanobis distance:** the distance from the centre of rest, accounting for correlations between features. It uses Ledoit-Wolf shrinkage, because there are about 100 rest runs and 342 features.

  The score is AUROC per person: the chance that a random stressor run looks more anomalous than a random rest run ([notebook 06](notebooks/06_reformulation.ipynb)).
- **T7 within-person feature importance:** for each person, the stressor mean minus the rest mean for every feature. A feature counts as important if it shifts the same way in most people: a Wilcoxon signed-rank test across people, Holm-corrected over all 342 features. This is easier to interpret than PCA components or forest importances, and it is not tied to any one model.

### 5.3 Responding to the feedback

| Question | Answer |
|---|---|
| **Why PCA?** | 342 features, many highly correlated, against only 791 labels. PCA was one of four ways to reduce the dimensions, kept only if it helped. **It didn't:** PCA + SVM 0.519, PCA + Gaussian NB 0.469 and PCA + KNN 0.359, against 0.541 for a Random Forest on all features. Its components also can't be interpreted. So it was replaced by feature importance (T7), which names real signals. |
| **Why linear regression?** | It was the simplest regression baseline for T3. It **diverged** (RMSE 115–150), because the least-squares solution is unstable with 254 correlated features. Ridge regularization fixed this: NASA-TLX RMSE 0.279 vs. 0.311 for the mean predictor. |
| **How do you plan to improve?** | Per-person calibration and one row per task run (+0.13 F1 for workload), nested tuning (+0.02), and reformulating the task away from the noisy stress questionnaire. |
| **Results are pretty bad.** | Workload reached the 0.50 target (0.541). Stress stayed at chance however the model or the sensors changed. The tests in this section show why: the body does respond, but the stress questionnaire doesn't track it. |
| **Reformulate as feature importance or anomaly detection?** | Both are done, and both work without labels. Anomaly detection reaches AUROC 0.82 [0.75, 0.88]. 25 features shift consistently, led by skin conductance. Predicting the condition reaches macro-F1 0.70 vs. 0.31. |

## 6. Experimental Results and Comparative Analysis

**Before and after.** The same Random Forest on fused inputs, adding one improvement at a time (macro-F1 per held-out person):

| Step | Workload (T2) | Stress (T1) |
|---|---|---|
| Stratified chance | 0.315 | 0.322 |
| Baseline: global scaling, one row per minute | 0.397 | 0.267 |
| + one row per task run | 0.477 | 0.317 |
| + per-person z-score (subject_z) | 0.524 | 0.341 |
| + nested tuning (best model) | **0.541** [0.497, 0.583] | 0.348 [0.308, 0.389] |

How to read figure 25:
- Each point is the average score over the 52 held-out people, and each vertical bar is its 95% CI.
- The dashed line is chance.
- Workload rises with every step and stays clear of chance. Stress only climbs up to the chance line.

![Before vs. after](reports/figures/25_before_after.png)

**All tuned models** (fused, subject_z, task level; [fig. 18](reports/figures/18_model_comparison.png)):

| Model | T2 workload | T1 stress | T1b High vs. not |
|---|---|---|---|
| Stratified chance | 0.315 | 0.322 | 0.478 |
| Random Forest (tuned) | **0.541** | 0.330 | 0.463 |
| ExtraTrees (tuned) | 0.525 | 0.333 | 0.493 |
| PCA + SVM-RBF (tuned) | 0.519 | 0.308 | 0.517 |
| LogReg L1/L2 (tuned) | 0.518 | 0.336 | 0.520 |
| HistGradBoost (tuned) | 0.510 | 0.340 | 0.530 |
| MI top-k + LogReg (tuned) | 0.502 | 0.335 | 0.483 |
| LDA (shrinkage) | 0.501 | 0.323 | 0.512 |
| PCA + Gaussian NB | 0.469 | **0.348** | **0.541** |
| PCA + KNN (tuned) | 0.359 | 0.290 | 0.471 |

- Seven of the nine models score 0.50–0.54 on workload. **The data preparation mattered more than the choice of model.**
- KNN is the worst, as the dimensionality analysis predicted ([fig. 14](reports/figures/14_knn_dimensionality.png)).
- For regression, Ridge beats the mean for NASA-TLX (RMSE 0.279 vs. 0.311), but nothing does for STAI (0.301 vs. 0.306).

![Model comparison](reports/figures/18_model_comparison.png)

**Sensor ablation** ([fig. 20](reports/figures/20_sensor_ablation.png)). For workload, every sensor alone beats chance (ECG 0.42, EDA 0.44, EMG 0.41, respiration 0.43, EEG 0.45). All physio together reaches 0.51, and adding EEG reaches 0.54, so the sensors complement each other. For stress, no sensor beats chance.

![Sensor ablation](reports/figures/20_sensor_ablation.png)

**Reformulated tasks: the body tracks the stressor.**

| Task | Input | Model | Score [95% CI] | Chance |
|---|---|---|---|---|
| T5 condition (4 classes), macro-F1 | physio | LogReg | 0.625 [0.559, 0.686] | 0.312 |
| T5 condition (4 classes), macro-F1 | fused | LogReg | **0.695 [0.633, 0.755]** | 0.310 |
| T5 rest vs. stressor, macro-F1 | fused | LogReg | 0.730 [0.659, 0.795] | 0.629 |
| T6 anomaly, AUROC | physio | Isolation Forest | 0.812 [0.740, 0.876] | 0.5 |
| T6 anomaly, AUROC | physio | Mahalanobis | 0.781 [0.715, 0.838] | 0.5 |
| T6 anomaly, AUROC | fused | Isolation Forest | **0.816 [0.749, 0.876]** | 0.5 |
| T6 anomaly, AUROC | fused | Mahalanobis | 0.813 [0.747, 0.874] | 0.5 |

![Objective-label confusion matrix](reports/figures/22_objective_confusion.png)

- **The condition is clearly readable.** Recall is 85% for the cognitive tasks and 81% for the VR plank, both on the same day as rest, so the model isn't just telling the days apart. Disassembly (97%) happens only on Day 2, so part of that score may be the day. Rest is the hardest class (33%), because each person has only one or two rest runs.
- **Anomaly detection works without any label.** The fused Isolation Forest ranks stressors above rest for 90% of people. The VR plank looks the most unlike rest, and mental arithmetic the least. Physio alone (0.81) is as good as physio + EEG (0.82), so a robot wouldn't need an EEG cap.

![Anomaly detection](reports/figures/23_anomaly_detection.png)

**The most important features, within each person.** 25 of the 342 features pass Holm correction: 11 EDA, 9 EEG, 3 EMG and 2 respiration.
- **The strongest is the skin-conductance level** (`EDA_mean`), which rises in 83% of people.
- Then come its variability and activity, EEG differential entropy (higher in about 80% of people), and lower breathing variability (`RRV_MadBB`).
- Heart-rate features shift on average, but not consistently enough across people to survive the correction.
- This agrees with the Random Forest importances for workload ([fig. 21](reports/figures/21_feature_importance.png)), where EDA peaks, shoulder EMG and HRV lead.

![Within-person feature importance](reports/figures/24_within_person_importance.png)

**Conclusion.**
1. **Workload can be read from wearables on people the model has never seen** (macro-F1 0.54 vs. 0.32), once each person's baseline is removed.
2. **Self-reported stress can't be,** but the body clearly reacts to the stressors: condition 0.70, anomaly AUROC 0.82. The limit is the coarse, person-relative questionnaire, not the sensors.
3. **For a robot, skin conductance is the single most useful signal,** and physio sensors alone are enough.

## 7. Team Contributions

| Name | Contribution | Sections Authored / Tasks Completed |
|---|---|---|
| Saroj Gautam (xey18) | **Data engineering:** resumable download with MD5 checks; loader joining features to labels (name map, repetition fix, EEG 5 s → 60 s); sensor-error cleaning; float count (847 M) | WP1: `download.py`, `load.py`, `schema.py`, `raw_signals.py`; §4.1 |
| Saroj Gautam | **EDA:** 12 figures (inventory, labels, manipulation check, raw signals, EEG quality, per-person offsets, correlations, missing values and outliers) | WP2: `eda.py`, `notebooks/01_eda.ipynb`; §4 |
| Saroj Gautam | **Baselines:** LOSO harness with bootstrap CIs and shuffled-label control; 6 models × 3 inputs × 2 scalings × 3 tasks; reproduction of the published numbers | WP3: `evaluation.py`, `baselines.py`, `notebooks/02_baselines.ipynb`; §5.1 |
| Saroj Gautam | **Improvements:** per-person calibration, task-level rows, per-sensor PCA, MI selection, 9 nested-tuned models, regularized regression, sensor ablation | WP4: `improvements.py`, `run_improvements.py`, `notebooks/03_improvements.ipynb`; §5.2, §6 |
| Saroj Gautam | **Reformulation (feedback):** objective labels, rest-trained anomaly detection, within-person feature importance | `stage_objective`, `stage_anomaly`, `stage_importance`; notebooks 04 and 06; §5.3, §6 |
| Saroj Gautam | **Reporting:** proposal, progress report, this final report, slides, unit tests (14) | WP5: `docs/`, `README.md`, `notebooks/05_presentation.ipynb`, `tests/` |

## 8. Next Steps & Mitigation Plan

**Milestones.** The plan from the progress report, plus the work added after the feedback. The owner of every task is Saroj Gautam.

| # | Milestone | Checkpoint | Status |
|---|---|---|---|
| 1 | Objective-label fallback for stress (condition, rest vs. stressor) | Sun, Nov 22 | **Done** Mon, Nov 30 (§6, notebook 04) |
| 2 | Manual vs. cobot classifier and paired test | Tue, Nov 24 | Dropped (see below) |
| 3 | Voting/stacking ensemble for workload | Wed, Nov 25 | Dropped (see below) |
| 4 | Per-person and per-task error analysis | Fri, Nov 27 | Dropped; the confusion matrix (fig. 19) covers the main point |
| 5 | README and figures refreshed; full rebuild from one command | Sat, Nov 28 | **Done** (Appendix) |
| 6 | Presentation slides | Sun, Nov 29 | **Done** Tue, Dec 1 |
| 7 | **Presentation** | **Tue, Dec 1** | **Delivered** |
| 8 | Anomaly detection (feedback) | Wed, Dec 2 | **Done** (§5.2, §6, notebook 06) |
| 9 | Within-person feature importance (feedback) | Thu, Dec 3 | **Done** (§5.2, §6, notebook 06) |
| 10 | Final report (this README and its PDF) | Thu, Dec 3 | **Done** |

**Final-week plan.**

| Task | Responsibility | Checkpoint |
|---|---|---|
| Proofread the report; rebuild the PDF if anything changes | Saroj Gautam | Fri, Dec 4 |
| Upload the report (README and PDF), slides, notebooks, code and GitHub link to Canvas | Saroj Gautam | Before the Canvas deadline |

**Future work.**
- **Personal anomaly detection:** calibrate each person's own rest at the start of a shift, then flag live deviations. This is the label-free direction this project points to.
- **Manual vs. cobot comparison:** a paired test of whether cobot work changes EDA or heart rate (planned milestone 2; not done).
- **A soft-voting ensemble** of the top workload models (milestone 3; not done). Seven models already lie within 0.04 of each other, so the expected gain is small.
- **Per-person error analysis:** Low workload is the hardest class, with 37% recall ([fig. 19](reports/figures/19_confusion_best.png)).

**Mitigation plan: if data, tasks or models need to change.**
- **Data:** every table and figure is committed under `reports/`, so the results can be checked without the 15 GB dataset or a rerun.
- **Tasks:** if a reformulated task had also stayed at chance, the conclusion would have become "physiology can't recover stress in this dataset". The plan held, because the objective labels and anomaly detection both worked.
- **Models and compute:** the fast models (LDA, Gaussian NB, Ridge, logistic regression) run in seconds, so the main results can be rebuilt on any laptop.
- **Team dynamics:** this is a solo project, so there is no hand-off risk. Small, tested commits keep a submittable version on `main` at all times.

**What changed from the milestone plan.** Milestones 2 (manual vs. cobot), 3 (ensemble) and 4 (error analysis) were dropped in reverse order, as the progress report's plan said they would be. The time went to the feedback's reformulation instead, because it answered the instructor's questions directly.

## 9. References & Links

1. A. Bussolan, S. Baraldo, O. Avram, P. Urcola, L. Montesano, L. M. Gambardella, A. Valente. "MultiPhysio-HRC: A Multimodal Physiological Signals Dataset for Industrial Human-Robot Collaboration." *Robotics* 14(12):184 (2025). https://doi.org/10.3390/robotics14120184
2. MultiPhysio-HRC dataset, Zenodo record 18668043 (v1, Feb 17, 2026, CC BY 4.0). https://zenodo.org/records/18668043
3. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12:2825–2830 (2011).
4. F. T. Liu, K. M. Ting, Z.-H. Zhou. "Isolation Forest." *IEEE ICDM* (2008).
5. O. Ledoit, M. Wolf. "A well-conditioned estimator for large-dimensional covariance matrices." *J. Multivariate Analysis* 88(2):365–411 (2004).
6. C. D. Spielberger. *Manual for the State-Trait Anxiety Inventory (STAI-Y)*. Consulting Psychologists Press (1983).
7. S. G. Hart, L. E. Staveland. "Development of NASA-TLX (Task Load Index)." *Advances in Psychology* 52:139–183 (1988).
8. CS 4347.001 course materials. https://github.com/AI4TXST/CS4347.001
9. Packages: numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, nbformat/jupyter, managed with `uv` (versions pinned in `uv.lock` and `requirements.txt`).

## 10. Submission Checklist

- [x] Expanded project proposal with feedback integrated (§2, §3, §5.3)
- [x] EDA with visual and statistical findings (§4, `notebooks/01_eda.ipynb`)
- [x] Baseline and improved methods and results (§5, §6, notebooks 02–04 and 06)
- [x] Team contributions table (§7)
- [x] Future and mitigation plans, milestones and final-week plan (§8)
- [x] Slides (`docs/Presentation.pdf`, `notebooks/05_presentation.ipynb`), code (`src/`, `notebooks/`) and PDF ready for upload

---

## Appendix: reproducing the results

The data lives outside the repository, in `~/Developer/datasets/machine-learning-project`. Set `MULTIPHYSIO_HRC_DATA` to use a different folder.

```
uv sync
uv run mlp download
uv run mlp download --signals
uv run mlp float-count
uv run mlp baselines --task T1
uv run mlp baselines --task T2
uv run mlp baselines --task T3
uv run mlp improve calibration
uv run mlp improve models --calibration subject_z --level task
uv run mlp improve regression --calibration subject_z --level task
uv run mlp improve ablation --calibration subject_z --level task --best "T1 stress=PCA + GaussianNB" "T2 load=RandomForest (tuned)" "T1b High vs not=PCA + GaussianNB"
uv run mlp improve objective --calibration subject_z --level task
uv run mlp improve anomaly --calibration subject_z --level task
uv run mlp improve importance --calibration subject_z --level task
uv run pytest
```

Every command writes to `reports/tables/`. The notebooks read those tables and save figures to `reports/figures/`:

| Notebook | Contents |
|---|---|
| `01_eda.ipynb` | EDA, figures 1–11 |
| `02_baselines.ipynb` | Baseline tables, per-person spread, confusion matrices, KNN vs. dimensionality |
| `03_improvements.ipynb` | Calibration, PCA, validation curves, model comparison, ablation, feature importance |
| `04_objective_labels.ipynb` | T5 objective labels |
| `05_presentation.ipynb` | Slides (`uv run jupyter nbconvert --to slides notebooks/05_presentation.ipynb`) |
| `06_reformulation.ipynb` | T6 anomaly detection, T7 within-person feature importance, before/after chart (figures 23–25) |

Rebuild a notebook with `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`.

**Code layout** (`src/machine_learning_project/`):

| Module | Purpose |
|---|---|
| `config.py` | Paths, seed, Zenodo checksums |
| `download.py` | Resumable download, MD5 check, safe unzip |
| `schema.py` | Key columns, task-name map, sensor groups, physiological bounds |
| `labels.py` | Per-person classes (μ ± σ/2) and per-person min-max scores |
| `load.py` | Joins features to labels; averages 5 s EEG onto the 60 s grid |
| `raw_signals.py` | Reads raw signals inside the zip; float count |
| `eda.py` | One function per EDA figure |
| `evaluation.py` | LOSO runner, task-level scoring, bootstrap CIs, shuffled-label control |
| `baselines.py`, `run_baselines.py` | Baseline pipelines and grid |
| `improvements.py`, `run_improvements.py` | Calibration, model zoo, objective labels, anomaly detection, within-person importance |
| `cli.py` | The `mlp` command |
