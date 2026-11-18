# Project Proposal Title:

**Decoding Stress and Cognitive Load in Human-Robot Collaboration from Multimodal Physiology: An End-to-End Machine Learning Pipeline**

CS 4347.001 Machine Learning, Fall 2026, Dr. Jelena Tešić.

## Teammates

* Saroj Gautam, NetID: xey18, sole team member. Roles: data engineering, exploratory data analysis, modeling and evaluation, and report writing.

## Project Abstract

Robots that work beside people need to know when a person is stressed or overloaded. These states are usually measured with questionnaires after the work is done, which is too late for a robot to adapt. This project builds an end-to-end scikit-learn pipeline that predicts self-reported **stress** and **cognitive load** from wearable physiology and EEG. The recordings were made while people did cognitive tasks, walked a virtual plank at height, and disassembled e-bike batteries both by hand and alongside a collaborative robot (cobot).

The project uses **MultiPhysio-HRC**, whose full physiological data were released on Zenodo in February 2026. The release covers 55 participants, with ECG, EDA, respiration, EMG and 12-channel dry EEG at 256 Hz. Participants rated stress (STAI-Y1), workload (NASA-TLX) and emotion (SAM) after every task. The dataset authors' default-setting baselines reach only F1 ≈ 0.33–0.37 on three stress classes under leave-one-subject-out (LOSO) testing, close to the 0.33 chance level, so there is clear room to improve.

The plan has three steps:

1. Reproduce and optimize a baseline: logistic regression, a decision tree, and a default Random Forest.
2. Attack the high-dimensionality curse, which here means ≈ 338 features against a few hundred task labels. The tools are feature selection, per-modality PCA, LDA and random projection.
3. Add per-subject standardization, plus tuned bagging, boosting, SVM and discriminant models inside `ColumnTransformer` pipelines.

Every model is scored on people it has never seen.

## Problem Statement

* **The problem and why it matters.** A robot can be physically safe and still feel threatening to the person working next to it. Low perceived safety raises stress and lowers acceptance of robots at work. Human-robot interaction (HRI) studies now measure perceived safety by decoding acute stress from ECG and EDA. A robot that can read stress and workload from wearable signals in real time could slow down, keep more distance, or hand back control. This project builds and rigorously tests that perception step offline.

* **Clear and complete statement of the problem.** Take a 60-second window of multichannel physiological and EEG signals recorded during a task. From it, predict the participant's self-reported state for that task:
    * **T1 (primary):** 3-class stress (Low / Medium / High), derived from STAI-Y1.
    * **T2:** 3-class cognitive load (Low / Medium / High), derived from NASA-TLX.
    * **T3:** regression of the normalized STAI-Y1 and NASA-TLX scores.
    * **T4 (stretch):** manual vs. cobot-assisted disassembly. This is a binary classifier plus a paired test of whether working with the cobot shifts stress markers.

    Following the dataset authors, classes are defined per subject from that subject's own score mean μ and standard deviation σ:
    * **Low:** below μ − σ/2.
    * **Medium:** between μ − σ/2 and μ + σ/2.
    * **High:** above μ + σ/2.

    Formally, for window *i* with signal matrix **X**ᵢ ∈ ℝ^(T×16) and feature map φ, the model predicts ŷᵢ = f(φ(**X**ᵢ)).

* **Benchmark and why.** The benchmark is the dataset authors' published LOSO baselines: default Random Forest, AdaBoost and XGBoost. They use the same data, labels and validation protocol, so the comparison is direct.

    | Task | Published LOSO result (best per input group) |
    |---|---|
    | T1 stress classes, F1 | 0.33 (physiological), 0.37 (EEG) |
    | T2 cognitive-load classes, F1 | 0.39 (physiological), 0.40 (EEG) |
    | T3 regression, RMSE (normalized 0–1) | STAI 0.20, NASA-TLX 0.19 (physiological) |

    A majority-class predictor gives the chance floor.

* **Where the data comes from and its characteristics.** The data are public on Zenodo (record 18668043, published February 17, 2026, CC BY 4.0). They come from the MultiPhysio-HRC project; the paper is Bussolan et al., *Robotics* 14(12):184. The data are time series and noisy, with several sources: dry-electrode EEG plus four peripheral sensors, recorded during real physical work with a robot. Each task has one questionnaire label, and labels are relative to each person.

* **Informal success measures.**
    * The reproduced default Random Forest lands within ±0.05 F1 of the published 0.33. This shows the pipeline is correct.
    * Improved models beat the published baselines on held-out subjects. The targets (not results) are macro-F1 ≥ 0.45 for T1, ≥ 0.50 for T2, and RMSE ≤ 0.17 for T3.
    * The gains hold beyond the bootstrap confidence intervals across subjects, and at the task level, not only the window level.
    * There is a clear answer to which signal source (peripheral physiology, EEG, or both) carries the information.

* **What I hope to achieve.** The goal is a reproducible, leakage-free pipeline and a benchmark table that beats the published baselines. A second goal is evidence on which sensors a stress-aware robot would actually need.

## Dataset

* **Dataset size and source (> 10 million floats).** The dataset is **MultiPhysio-HRC** on Zenodo (record 18668043, v1, published February 17, 2026, CC BY 4.0). It is not from Kaggle. The release totals 15.7 GB: `physiological_data.zip` (15.3 GB raw signals), `features.zip` (410.6 MB), `participants_task_overview.csv` and a README.
    * The 16 channels at 256 Hz give 4,096 floats per second, so 10 M floats is only about 41 minutes of recording.
    * With 97 recording sessions (55 on Day 1 + 42 on Day 2), even 10 minutes per session gives ≈ 238 M floats.
    * 15.3 GB of raw signal is consistent with well over 10 M floats. The exact count is verified when the data are downloaded.

* **Source, format, and suitability for the goal.**
    * **Collection:** the MultiPhysio-HRC authors collected the data with Bitbrain devices (Versatile Bio for peripheral signals, Diadem for EEG) and acquired them with SennsLab.
    * **Format:** raw per-subject, per-task signal recordings, precomputed feature tables, and a task overview CSV. A companion GitHub repository provides preprocessing and feature-extraction code under the MIT license.
    * **Why it suits the goal:** it is one of the few public datasets recorded during **real human-robot collaboration** with validated stress and workload questionnaires after each task. It also contains a perceived physical-danger stressor (the VR plank walk at height) and a robot-attitude measure (NARS).
    * **Not used:** the dataset's webcam facial action units, voice recordings and Whisper text embeddings, because the course rules exclude image, video and NLP data.

* **Highlights: instances and attributes.**

    **Participants and protocol**

    | Item | Value |
    |---|---|
    | Participants | 55 on Day 1; 42 returned for Day 2; age 27.98 ± 10.22 years; 48 male, 7 female |
    | Day 1 tasks | Rest (2 min); Stroop color-word (3 min, two levels); N-Back (2 min); mental arithmetic (2 min); Tower of Hanoi (untimed); guided breathing (2 min); VR plank walk at height |
    | Day 2 tasks | Rest (5 min); manual e-bike battery disassembly; cobot-assisted disassembly (Fanuc CRX-20, voice-controlled); each repeated up to 5 times |
    | Instances | Raw: one row per sample (T × 16 per session). Modeling: N windows ≈ 2 × total recorded minutes (60 s windows, 30 s step). Labels: ≈ 400–800 task-level rows |

    **Raw signal attributes (256 Hz).** The ranges below are typical physiological values, to be confirmed in the EDA.

    | Attribute | Description | Unit / typical range |
    |---|---|---|
    | `ECG` | Electrocardiogram, V2 lead | mV, roughly −1 to 3 |
    | `EDA` | Electrodermal activity, non-dominant hand | µS, ≥ 0 (typically 0.1–30) |
    | `RESP` | Chest respiration band | relative amplitude |
    | `EMG` | Electromyogram, right trapezius | mV / µV, signed |
    | `EEG_AF7, EEG_Fp1, EEG_Fp2, EEG_AF8, EEG_F3, EEG_F4, EEG_P3, EEG_P4, EEG_PO7, EEG_O1, EEG_O2, EEG_PO8` | 12 dry-electrode EEG channels, left-earlobe reference | µV, roughly ±100 |

    **Label and subject attributes**

    | Attribute | Description | Range |
    |---|---|---|
    | `STAI_Y1` | State anxiety after each task (20 items) | 20–80; min-max normalized per subject to 0–1 |
    | `NASA_TLX` | Workload across 6 dimensions | 0–100; normalized per subject to 0–1 |
    | `SAM_valence`, `SAM_arousal`, `SAM_dominance` | Self-Assessment Manikin | 1–5 |
    | `stress_class`, `load_class` | Derived labels | {Low, Medium, High} |
    | `NARS` | Negative Attitudes toward Robots Scale, once per participant | questionnaire total |
    | `age`, `sex` | Demographics | years; {M, F} |
    | `subject`, `day`, `task`, `repetition` | Identifiers used for grouping and splitting | categorical |

    **Provided features (≈ 338 per window, from `features.zip`)**
    * **ECG / heart-rate variability:** mean and SD heart rate, SDNN, RMSSD, pNN50, LF, HF, LF/HF, sample entropy.
    * **EDA:** tonic level (SCL) mean and slope; phasic peak (SCR) count, amplitude and rise time.
    * **Respiration:** rate, amplitude variability, inhale/exhale ratio.
    * **EMG:** RMS, mean and median frequency.
    * **EEG** (88 features, as in the paper): δ, θ, α, β and γ band power per channel (Welch PSD); θ/α ratios at F3/P3 and F4/P4; differential entropy; sample entropy.

* **Known challenges.**
    * **Coarse labels:** there is one label per task, so the effective sample size is the number of tasks, not windows.
    * **Relative labels:** labels are relative to each subject.
    * **Noisy EEG:** dry electrodes give noisy EEG.
    * **Missing Day 2:** 13 subjects have no Day 2 recordings.
    * **Imbalance:** about 31% / 38% / 31% Low / Medium / High if scores are near-normal, but uneven with only ≈ 7 tasks per subject.
    * **Few female participants:** only 7 of 55.

    Missing values are handled with `SimpleImputer(strategy="median")`, fit inside each training fold. Sensor errors outside physiological bounds are set to NaN. Labels are never imputed.

## Methodology

Every method below is taught in the CS 4347 lectures or practice notebooks. The source is given in brackets. Two choices extend course material to fit this data, and both are explained where they appear.

* **Exploratory data analysis** [`1.SeabornEDA4Penguins.ipynb`; Machine Learning Tools: pandas/Seaborn]:
    * inventory and an exact float count;
    * label distributions per task and per subject;
    * a check that stressful tasks score above rest;
    * raw-signal plots (rest vs. VR plank);
    * EEG channel-quality heatmap;
    * feature distributions by class;
    * per-subject boxplots;
    * correlation heatmap;
    * pairplot of the top features;
    * outlier inspection with boxplots and physiological bounds.

* **Features.** The ≈ 338 features come from the dataset's own `features.zip` (≈ 250 peripheral + 88 EEG features per window). No custom signal processing is needed. The raw `physiological_data.zip` is used for the EDA and the > 10 M-float requirement.

* **Evaluation protocol.**
    * **Leave-one-subject-out cross-validation** [extends Leave-One-Out CV, Supervised Learning lecture]. Instead of leaving out one observation, all windows of one participant are held out (`LeaveOneGroupOut`). Windows from the same person are strongly correlated, so a random split would leak and inflate scores. This is also the protocol of the published benchmark.
    * **Hyperparameter tuning** with cross-validation and validation curves [Machine Learning Tools: Model Selection and Evaluation; `3.Hyperparameters-and-Model-Validation.ipynb`], using `GridSearchCV` inside the training subjects only.
    * **No leakage:** imputers, scalers, reducers and models all sit inside one `Pipeline` / `ColumnTransformer` that is re-fit in every fold [`4.columnTransformer.ipynb`: leak-free preprocessing].
    * **Metrics** [Supervised Learning lecture; AdaBoost/GB lecture code]: precision, recall, F1 (macro-averaged over the three classes) and the confusion matrix for T1/T2; RMSE, MAE and R² for T3 [Regression lectures]. All are reported as mean ± SD across held-out subjects.
    * **Confidence intervals** from bootstrap resampling over subjects [bootstrapping, Regression 3 lecture].

* **Baseline tools.**
    * `StandardScaler` + `LogisticRegression` [Logistic Regression lecture; `3.logistic-regression.ipynb`].
    * `DecisionTreeClassifier` [Supervised Learning and Regression 3 lectures; `3.Decision-tree-for-classification.ipynb`].
    * k-nearest neighbors [Supervised Learning lecture; `4.knnHDdegradation.ipynb`], which also shows how badly a distance-based model suffers in ≈ 338 dimensions.
    * Default `RandomForestClassifier` and `AdaBoostClassifier`, to reproduce the published numbers [Random Forest lecture; HD/Boosting lecture].
    * All ≈ 338 features with global scaling and default hyperparameters. A majority-class predictor gives the chance floor.

* **Improvement tools.**
    1. **Per-subject standardization** [`StandardScaler`, applied per participant]. Each feature is z-scored using that participant's own rest-period windows. This matches labels that are already defined per subject, and it is the second extension of course material.
    2. **High-dimensionality mitigation** [HD/Boosting and Dimensionality Reduction lectures; project instructions]:
        * **PCA** with a scree/elbow cutoff at ≥ 85% variance [`4.pcaElbowSelection.ipynb`], run per modality (peripheral vs. EEG) inside a `ColumnTransformer`;
        * **LDA** as a supervised projection, compared with PCA [`4.pcaLDAprojections.ipynb`];
        * **random projection** and **factor analysis** as alternative reducers [HD lecture summary table];
        * **feature selection** with recursive feature elimination (RFE) and mutual information [HD lecture: attribute-based mitigation];
        * **t-SNE / UMAP** for visualization of the reduced space only [`4.tSneDiagnostics.ipynb`].
    3. **Modality-aware preprocessing** with `ColumnTransformer` + `SimpleImputer` + `StandardScaler`, and `OneHotEncoder` for sex [`4.columnTransformer.ipynb`; Machine Learning Tools: Transforming & Pre-processing].
    4. **Regularization** [Regression 2 lecture: Ridge, Lasso; HD lecture: ElasticNet]: L1/L2/elastic-net penalties in logistic regression; `Ridge`, `Lasso` and `ElasticNet` for T3.
    5. **Bagging** [Random Forest lecture; `4.rfOOBeval.ipynb`, `4.treeVarReduction.ipynb`]: a tuned Random Forest (m = √p, out-of-bag error), compared with Extra Trees.
    6. **Boosting** [HD/Boosting lecture; `4.adaBoostLearningRate.ipynb`, `4.gradientBoosting.ipynb`]: AdaBoost with a tuned learning rate, and `GradientBoostingClassifier` / `Regressor` benchmarked on raw, PCA-reduced and curated feature sets, mirroring the notebook's blind/PCA/curated comparison.
    7. **SVM with a radial kernel** [Random Forest & SVM lecture; `3.SVM.ipynb`], tuned over `C` and `gamma` on the reduced features.
    8. **Discriminant classifiers** [Dimensionality Reduction & Discriminant Analysis lecture]: LDA and Gaussian Naive Bayes as fast, low-variance classifiers for the small number of task labels.
    9. **Class imbalance** [NN lecture: inverse-frequency class weights w_k = N / (K · N_k)]: `class_weight="balanced"`, which uses the same formula, for logistic regression, trees, forests and SVM.
    10. **Stretch: multilayer perceptron** [NN-MLP lecture and notebooks]: a small MLP on the reduced features with weighted cross-entropy, dropout/weight decay and early stopping.
    11. **Stretch: voting / stacking ensemble** of the best models [Regression 3 lecture: ensembles].

* **Analysis.**
    * **Modality ablation:** peripheral only vs. EEG only vs. fused.
    * **Variable importance** from the Random Forest [Random Forest lecture].
    * **Error analysis** per subject and per task.
    * **T4 (stretch):** manual vs. cobot classifier with the same pipeline.

* **Tools.** Python 3 with numpy, pandas, scikit-learn, seaborn and matplotlib (PyTorch only for the stretch MLP). There is no Kaggle data, no Hugging Face `pipeline()`, no generative models and no NLP.

## Teaming Strategy

Saroj Gautam is the sole team member and owns every task. Progress is tracked in a weekly self-check against the matrix below. Questions go to the instructor through MS Teams.

### Role Assignments and Commitment Matrix

* **Project assignments and completion plan.**

| Work package | Owner | Commitment | Definition of done |
|---|---|---|---|
| WP1 Download data, build loader, verify > 10 M floats | Saroj Gautam | 4 hrs/week | All sessions load; float count recorded |
| WP2 Exploratory data analysis | Saroj Gautam | 3 hrs/week | `01_eda.ipynb` with 8–10 saved figures |
| WP3 Baseline + LOSO harness | Saroj Gautam | 4 hrs/week | Default RF within ±0.05 of the published F1; baseline table |
| WP4 High-dimensionality mitigation + improved models | Saroj Gautam | 5 hrs/week | Baseline vs. improved benchmark table with bootstrap confidence intervals |
| WP5 Reports: `README.md` / `.md`, `.py`, figures, PDF, slides | Saroj Gautam | 2 hrs/week | All files uploaded to Canvas for each assignment |

* **Collaboration tools and how success is ensured.**
    * **Code:** a GitHub repository with `src/` (loading, features, pipelines) and numbered notebooks.
    * **Reproducibility:** a pinned `requirements.txt`, a fixed `random_state`, and one command that rebuilds every figure and table.
    * **Communication and tracking:** MS Teams for course questions, and a checklist in the repository README.
    * **Rule:** no result enters the report unless it was produced by the shared pipeline.

## Mitigation Plan

* **What will be the data/task/method alternative?**

| Dimension | Primary | Alternative | Switch if |
|---|---|---|---|
| Data (stress) | MultiPhysio-HRC (Zenodo, Feb 2026) | **Neurophysiological Dataset of Stress Resilience During Human-Computer Interaction** (PhysioNet v1.0.0, Feb 27, 2026; ODbL v1.0; 19.1 GB). 35 participants; 32-channel EEG, prefrontal fNIRS, pupil diameter, and Empatica E4 (EDA, BVP, HR, skin temperature); MATB-II task in six phases: rest, work, stress, recovery, stress, recovery. | Download fails, the data can't be parsed, or the real float count < 10 M |
| Data (human-robot) | MultiPhysio-HRC Day 2 | **RITHM: Robotic Inductive Tasks to monitor Human Mental state** (Zenodo, Jan 27, 2026; CC BY 4.0; 18.3 GB; BIDS format). 30 participants × 2 sessions; EEG, ECG, EDA, PPG; response times, accuracy and mental-effort ratings. | Too few or too noisy cobot sessions for T4 |
| Task | 3-class STAI stress | Binary High vs. not-High stress; or objective protocol labels (rest vs. Stroop vs. VR plank vs. disassembly) | Macro-F1 stays ≤ 0.35 after normalization |
| Method: features | Peripheral + EEG (≈ 338 features) | Peripheral only, after dimensionality reduction | Most EEG channels fail the quality check |
| Method: models | Tuned RF / HGB / SVM | Regularized logistic regression + LDA on per-modality PCA features | Learning curves show large train–test gaps |
| Method: compute | LOSO on all windows with grid search | One row per task; smaller grids; fewer folds for tuning only | A full run takes more than 2 hours on a laptop |

* **What if a teammate is MIA?** This is a solo project, so the equivalent risk is my own schedule slipping. The *minimum viable project* is the T1 baseline, one high-dimensionality method and one tuned ensemble, all under LOSO. T3, T4, the MLP and stacking can be dropped. If teammates join later, each owns whole work packages, so one person's absence never blocks the others.

* **What if your baseline is GIGO (garbage in, garbage out)?** The published baselines are already near chance, so this is a real risk. The plan tests for it in order:
    1. **Check the input.** EDA must confirm that stressful tasks have higher STAI and NASA-TLX scores than rest, and that heart rate and EDA rise on the VR plank. If not, fix the labels or segmentation before modeling.
    2. **Check for leakage and bugs.** Train on shuffled labels; scores must fall to chance. The reproduced default Random Forest must match the published F1 within ±0.05.
    3. **Check the target.** If self-reported classes stay unlearnable after per-subject normalization, switch T1 to protocol labels (task type). These are objective and still test whether physiology tracks the stressor.
    4. **Check the unit of analysis.** Evaluate at task level and restrict to the cleanest peripheral signals (ECG, EDA, RESP).
    5. **Switch data** to the PhysioNet 2026 stress-resilience dataset. Its stress and recovery phases are objective labels, which gives a cleaner test of the pipeline.

    If a negative result survives all of these checks, it is itself a finding: per-task self-reports are too coarse for window-level decoding. It would be reported as such.

---

### References

1. A. Bussolan, S. Baraldo, O. Avram, P. Urcola, L. Montesano, L. M. Gambardella, A. Valente. "MultiPhysio-HRC: A Multimodal Physiological Signals Dataset for Industrial Human-Robot Collaboration." *Robotics* 14(12):184 (2025); arXiv:2510.00703. https://doi.org/10.3390/robotics14120184
2. MultiPhysio-HRC dataset, Zenodo record 18668043 (v1, Feb 17, 2026, CC BY 4.0): https://zenodo.org/records/18668043 ; code: https://github.com/automation-robotics-machines/MultiPhysio-HRC
3. S. Roy, J. Nuamah. "Neurophysiological Dataset of Stress Resilience During Human-Computer Interaction" (v1.0.0). PhysioNet (2026). https://doi.org/10.13026/x3vc-p627
4. M. Rihet, A. Clodic, G. Sarthou, L. Fredon, R. N. Roy. "RITHM Dataset: Robotic Inductive Tasks to monitor Human Mental state" (v1). Zenodo (2026). https://doi.org/10.5281/zenodo.18385846
5. M. Rihet, A. Clodic, G. Sarthou, A. Sanmarti-Decool, R. N. Roy. "A Set of Robotic Inductive Tasks to Monitor Human Cognitive Effort." *International Journal of Social Robotics* 18:12 (2026). https://doi.org/10.1007/s12369-025-01353-z
6. "Indoor Human–Mobile Robot Encounters: A Transdisciplinary Study on Perceived Safety." *ACM Transactions on Human-Robot Interaction*. https://dl.acm.org/doi/10.1145/3803850
7. "Integrating Perceptions: A Human-Centered Physical Safety Model for Human-Robot Interaction." arXiv:2507.06700 (2025).
8. M. Rubagotti et al. "Perceived Safety in Physical Human Robot Interaction — A Survey." arXiv:2105.14499 (2021).
9. CS 4347.001 practice notebooks: https://github.com/AI4TXST/CS4347.001/tree/main/practice
