"""Column names, task-name harmonisation and modality groups for MultiPhysio-HRC.

Facts verified against the Zenodo v1 release (features.zip):
- bio_features_60s.csv: keys ID, Class, Repetition, Window + 264 physio features
  (HRV 74, EDA 137, EMG 16, RSP/RRV/RAV 37), non-overlapping 60 s windows.
- eeg_features_5s.csv: same keys + 88 EEG features, non-overlapping 5 s windows.
- labels.csv: one row per questionnaire; Class spelled differently, Repetition
  starts at 1 (features start at 0 for single-run tasks), no Day column.
"""

from __future__ import annotations

KEYS = ["ID", "Class", "Repetition"]
WINDOW_KEYS = KEYS + ["Window"]

BIO_WINDOW_S = 60
EEG_WINDOW_S = 5
EEG_PER_BIO = BIO_WINDOW_S // EEG_WINDOW_S  # 12 EEG windows per physio window

# labels.csv spelling -> feature-file spelling
LABEL_CLASS_MAP = {
    "Hanoi": "hanoi",
    "MAT": "mat",
    "N-Back": "n-back",
    "vr-job simulator": "vr-job-sim",
}

DAY2_TASKS = {"cobot-task", "manual-task"}
MULTI_REP_TASKS = DAY2_TASKS  # repetitions 1..5 in both files
# rest: label rep 1 = Day-1 rest (feature rep 0); label rep 2 = Day-2 rest (feature rep 1).
# Feature rest rep 2 has no questionnaire.

TASK_ORDER = [
    "rest", "stroopeasy", "stroophard", "n-back", "mat", "hanoi",
    "meditation", "vr-plank", "vr-job-sim", "manual-task", "cobot-task",
]

# Questionnaire columns in labels.csv
STAI = "STAI"  # 20-80
NASA = "NASA"  # 0-100 (mean of the six subscales, scaled)
SUBJECT_COLS = ["Age", "Gender", "Experience", "NARS_S1", "NARS_S2", "NARS_S3"]

PHYSIO_PREFIXES = {
    "ECG": ("HRV_",),
    "EDA": ("EDA_",),
    "EMG": ("EMG_",),
    "RESP": ("RSP_", "RRV_", "RAV_"),
}
EEG_PREFIXES = ("EEG_", "ThF")  # band powers/entropies per channel + theta/alpha ratios

# Diadem channel order, assumed to match EEG_0..EEG_11 (README order).
EEG_CHANNELS = ["AF7", "Fp1", "Fp2", "AF8", "F3", "F4", "P3", "P4", "PO7", "O1", "O2", "PO8"]
EEG_BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
# Band powers and theta/alpha ratios must be >= 0. The release has ~0.15% negative
# band-power cells (around -30, concentrated in a few subjects/channels): sensor errors.
EEG_NONNEGATIVE = tuple(f"_{b}" for b in EEG_BANDS) + ("ThF",)

# Plausible physiological ranges; values outside are treated as sensor errors -> NaN.
BOUNDS = {
    "HRV_MeanNN": (270.0, 2000.0),  # ms -> HR 30-220 bpm
    "HRV_MinNN": (250.0, 2000.0),
    "HRV_MaxNN": (270.0, 3000.0),
}


def modality_of(col: str) -> str | None:
    for mod, prefixes in PHYSIO_PREFIXES.items():
        if col.startswith(prefixes):
            return mod
    if col.startswith(EEG_PREFIXES):
        return "EEG"
    return None


def feature_columns(columns, modality: str) -> list[str]:
    """modality: 'physio', 'eeg', 'fused', or a single sensor ('ECG', 'EDA', 'EMG', 'RESP')."""
    mods = {
        "physio": set(PHYSIO_PREFIXES),
        "eeg": {"EEG"},
        "fused": set(PHYSIO_PREFIXES) | {"EEG"},
    }.get(modality, {modality})
    return [c for c in columns if modality_of(c) in mods]
