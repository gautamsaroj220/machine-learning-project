"""Read raw/filtered signal CSVs directly from physiological_data.zip (no full extraction)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .config import SIGNAL_ZIP, TABLES_DIR

FS = 256  # Hz
TIME_LIKE = re.compile(r"time|stamp|marker|sample|index|unnamed|^id$|class|repetition|label", re.IGNORECASE)


def members(kind: str = "raw", zip_path: Path = SIGNAL_ZIP) -> list[str]:
    """CSV members under physiological_data/<kind>/subj*/..."""
    with zipfile.ZipFile(zip_path) as zf:
        return sorted(
            n for n in zf.namelist()
            if n.endswith(".csv") and f"/{kind}/" in f"/{n}" and not n.split("/")[-1].startswith("._")
        )


def parse_member(name: str) -> tuple[str, str]:
    """Return (subject folder, file stem) from a zip member path."""
    parts = Path(name).parts
    return parts[-2], Path(parts[-1]).stem


def signal_columns(columns) -> list[str]:
    return [c for c in columns if not TIME_LIKE.search(str(c))]


def read_session(name: str, zip_path: Path = SIGNAL_ZIP, nrows: int | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf, zf.open(name) as f:
        return pd.read_csv(f, nrows=nrows)


def float_count(kind: str = "raw", zip_path: Path = SIGNAL_ZIP, chunksize: int = 500_000) -> dict:
    """Exact number of numeric signal values (rows x signal columns) in every session file."""
    sessions = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in tqdm(members(kind, zip_path), desc=f"counting {kind}", mininterval=5):
            rows = cells = 0
            with zf.open(name) as f:
                for chunk in pd.read_csv(f, chunksize=chunksize):
                    sig = chunk[signal_columns(chunk.columns)].select_dtypes("number")
                    rows += len(chunk)
                    cells += int(sig.notna().to_numpy().sum())
                    n_sig = sig.shape[1]
            subj, task = parse_member(name)
            sessions.append({"file": name, "subject": subj, "task": task, "rows": rows,
                             "signal_columns": n_sig, "floats": cells, "minutes": rows / FS / 60})
    df = pd.DataFrame(sessions)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"signal_inventory_{kind}.csv", index=False)
    summary = {
        "kind": kind, "files": len(df), "subjects": int(df.subject.nunique()),
        "total_floats": int(df.floats.sum()), "total_hours": round(float(df.minutes.sum()) / 60, 2),
    }
    (TABLES_DIR / "float_count.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    return summary
