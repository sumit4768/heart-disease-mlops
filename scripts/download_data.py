"""Download the UCI Heart Disease (Cleveland) dataset.

Usage:
    python scripts/download_data.py            # download + build cleaned CSV
    python scripts/download_data.py --force    # re-download even if present

The official UCI file is tried first. If UCI is unreachable (it is sometimes
rate-limited or blocked on corporate networks), byte-identical mirrors are
tried and the file is checked against a known MD5 checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart import config  # noqa: E402
from heart.data import build_clean_dataset  # noqa: E402

SOURCES = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "https://raw.githubusercontent.com/nyuvis/datasets/master/heart/processed.cleveland.data",
    "https://raw.githubusercontent.com/lanpa/tensorboardX/master/examples/processed.cleveland.data",
]
EXPECTED_MD5 = "2d91a8ff69cfd9616aa47b59d6f843db"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download(dest: Path, force: bool = False) -> Path:
    if dest.exists() and not force and md5(dest) == EXPECTED_MD5:
        print(f"[ok] {dest} already present (checksum verified)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in SOURCES:
        try:
            print(f"[..] downloading {url}")
            with urllib.request.urlopen(url, timeout=30) as resp:
                dest.write_bytes(resp.read())
        except Exception as exc:  # network errors, HTTP errors
            print(f"[!!] failed: {exc}")
            continue
        if md5(dest) == EXPECTED_MD5:
            print(f"[ok] saved to {dest} (checksum verified)")
            return dest
        print("[!!] checksum mismatch, trying next source")
    raise SystemExit("Could not download the dataset from any source.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download")
    args = parser.parse_args()
    download(config.RAW_PATH, force=args.force)
    df = build_clean_dataset()
    print(f"[ok] cleaned dataset: {df.shape[0]} rows -> {config.CLEAN_PATH}")


if __name__ == "__main__":
    main()
