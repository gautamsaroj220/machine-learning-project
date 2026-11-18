"""Download the MultiPhysio-HRC release from Zenodo with resume and MD5 verification."""

from __future__ import annotations

import hashlib
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from .config import EXTRACTED_DIR, RAW_DIR, ZENODO_FILES, zenodo_url

CHUNK = 1 << 20


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def _fetch_into(name: str, part: Path, size: int) -> None:
    """One HTTP request appending to `part` from its current size. May stop early."""
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(zenodo_url(name), headers={"User-Agent": "mlp-downloader"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if start and resp.status != 206:  # server ignored Range: restart
            start = 0
        with part.open("ab" if start else "wb") as f, tqdm(
            total=size, initial=start, unit="B", unit_scale=True, desc=name, mininterval=30
        ) as bar:
            while block := resp.read(CHUNK):
                f.write(block)
                bar.update(len(block))


def download(name: str, dest_dir: Path = RAW_DIR, verify: bool = True, max_attempts: int = 50) -> Path:
    """Download one file, resuming via HTTP Range until the full size has arrived.

    A dropped connection can end the response early without an error, so the
    file is only renamed into place once its size matches the record.
    """
    size, md5 = ZENODO_FILES[name]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size == size:
        print(f"{name}: already downloaded")
    else:
        part = dest.with_name(dest.name + ".part")
        for attempt in range(1, max_attempts + 1):
            try:
                _fetch_into(name, part, size)
            except OSError as e:  # URLError, timeouts, resets
                print(f"{name}: attempt {attempt} interrupted ({e}); resuming", flush=True)
                time.sleep(min(60, 5 * attempt))
            got = part.stat().st_size if part.exists() else 0
            if got == size:
                break
            if got > size:
                raise RuntimeError(f"{name}: got {got} bytes, more than expected {size}")
            print(f"{name}: {got}/{size} bytes after attempt {attempt}; resuming", flush=True)
        else:
            raise RuntimeError(f"{name}: incomplete after {max_attempts} attempts")
        part.rename(dest)
    if verify:
        got = md5sum(dest)
        if got != md5:
            raise RuntimeError(f"{name}: MD5 mismatch (got {got}, expected {md5})")
        print(f"{name}: MD5 OK")
    return dest


def extract_features(zip_path: Path = RAW_DIR / "features.zip") -> Path:
    """Unpack features.zip into the extracted dir, refusing paths that escape it."""
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    root = EXTRACTED_DIR.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = (EXTRACTED_DIR / info.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError(f"unsafe path in zip: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return EXTRACTED_DIR
