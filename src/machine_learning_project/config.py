"""Project-wide paths, seeds and dataset metadata."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data lives outside the repo (see the MacBook dev setup: ~/Developer/datasets/<project>).
DATA_DIR = Path(
    os.environ.get(
        "MULTIPHYSIO_HRC_DATA",
        Path.home() / "Developer" / "datasets" / "machine-learning-project",
    )
)
RAW_DIR = DATA_DIR / "raw"  # downloaded archives, untouched
EXTRACTED_DIR = DATA_DIR / "extracted"  # unpacked features.zip
FEATURES_DIR = EXTRACTED_DIR / "features"
SIGNAL_ZIP = RAW_DIR / "physiological_data.zip"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

SEED = 42

ZENODO_RECORD = "18668043"
ZENODO_FILES: dict[str, tuple[int, str]] = {
    # name: (size in bytes, md5) from the Zenodo API
    "README.md": (5179, "41de7cdb7ae2f24e4f2a0a690ba65f4f"),
    "participants_task_overview.csv": (4941, "887165cda42dfa564b74c22f2802bbaf"),
    "features_table.pdf": (39603, "b1eb9896df055f6e19877a8f0989b732"),
    "features.zip": (410583917, "00ac3956455aa9061efb70f2fe7ec196"),
    "physiological_data.zip": (15329842648, "75d97dc1327e5af49f9cce8d9e729867"),
}
SMALL_FILES = [n for n in ZENODO_FILES if n != "physiological_data.zip"]


def zenodo_url(name: str) -> str:
    return f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{name}/content"
