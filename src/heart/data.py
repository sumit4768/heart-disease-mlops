"""Loading and cleaning of the UCI Heart Disease (Cleveland) data."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from heart import config

logger = logging.getLogger(__name__)

VALID_RANGES = {
    "age": (1, 120),
    "trestbps": (50, 250),
    "chol": (80, 700),
    "thalach": (50, 250),
    "oldpeak": (0, 10),
}


def load_raw(path: str | Path = config.RAW_PATH) -> pd.DataFrame:
    """Read the raw comma-separated file. Missing values are encoded as '?'."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    return pd.read_csv(path, header=None, names=config.RAW_COLUMNS, na_values="?")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a typed, de-duplicated frame with a binary ``target`` column.

    Missing values are deliberately *kept* as NaN: imputation happens inside the
    sklearn Pipeline so it is fitted on training folds only and is re-applied
    identically at inference time.
    """
    out = df.copy()
    out = out.apply(pd.to_numeric, errors="coerce")

    # num is 0 (no disease) .. 4 (severe). The task is presence vs absence.
    out[config.TARGET] = (out["num"] > 0).astype(int)
    out = out.drop(columns=["num"])

    # Physiologically impossible values become NaN so the imputer handles them.
    for col, (lo, hi) in VALID_RANGES.items():
        bad = ~out[col].between(lo, hi) & out[col].notna()
        if bad.any():
            logger.warning("Setting %d out-of-range %s values to NaN", bad.sum(), col)
            out.loc[bad, col] = np.nan

    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    if len(out) != before:
        logger.info("Dropped %d duplicate rows", before - len(out))

    int_cols = config.BINARY_FEATURES + ["cp", "restecg", "slope"]
    out[int_cols] = out[int_cols].astype("Int64")
    return out


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column."""
    counts = df.isna().sum()
    return (
        pd.DataFrame({"missing": counts, "pct": (counts / len(df) * 100).round(2)})
        .query("missing > 0")
        .sort_values("missing", ascending=False)
    )


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[config.INPUT_FEATURES].astype(float)
    y = df[config.TARGET].astype(int)
    return X, y


def build_clean_dataset(
    raw_path: str | Path = config.RAW_PATH, out_path: str | Path = config.CLEAN_PATH
) -> pd.DataFrame:
    df = clean(load_raw(raw_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows x %d cols to %s", *df.shape, out_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    frame = build_clean_dataset()
    print(frame.head())
    print(missing_report(frame))
