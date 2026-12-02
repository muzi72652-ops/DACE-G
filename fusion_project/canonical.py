from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

QC_GOOD = 0
QC_SUSPECT = 1
QC_ERROR = 2
QC_FILLED = 3
QC_CORRECTED = 4
QC_UNCHECKED = 9

CANONICAL_COLUMNS = [
    "time_bjt",
    "source",
    "site_id",
    "lat",
    "lon",
    "elev",
    "height_agl",
    "variable",
    "value",
    "unit",
    "qc_flag",
    "qc_score",
    "qc_reason",
    "uncertainty",
    "raw_path",
]

DEFAULTS = {
    "lat": np.nan,
    "lon": np.nan,
    "elev": np.nan,
    "height_agl": 0.0,
    "unit": "",
    "qc_flag": QC_UNCHECKED,
    "qc_score": 1.0,
    "qc_reason": "",
    "uncertainty": np.nan,
    "raw_path": "",
}


def localize_to_beijing(values: Iterable, source_timezone: str = "UTC") -> pd.Series:
    """Convert source timestamps to naive Beijing time for all downstream alignment."""
    parsed = pd.to_datetime(pd.Series(values), errors="coerce")
    source_timezone = source_timezone or "UTC"

    if getattr(parsed.dt, "tz", None) is None:
        localized = parsed.dt.tz_localize(
            source_timezone,
            ambiguous="NaT",
            nonexistent="shift_forward",
        )
    else:
        localized = parsed.dt.tz_convert(source_timezone)

    return localized.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)


def ensure_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a canonical long-table dataframe without changing measured values."""
    canonical = df.copy()

    for column in CANONICAL_COLUMNS:
        if column not in canonical.columns:
            canonical[column] = DEFAULTS.get(column, pd.NA)

    if "time_utc" in canonical.columns and "time_bjt" not in df.columns:
        canonical["time_bjt"] = localize_to_beijing(canonical["time_utc"], "UTC")

    if "time_bjt" in canonical.columns:
        parsed_time = pd.to_datetime(canonical["time_bjt"], errors="coerce")
        if getattr(parsed_time.dt, "tz", None) is not None:
            parsed_time = parsed_time.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        canonical["time_bjt"] = parsed_time

    if "value" in canonical.columns:
        canonical["value"] = pd.to_numeric(canonical["value"], errors="coerce")

    canonical["qc_flag"] = canonical["qc_flag"].fillna(QC_UNCHECKED).astype(int)
    canonical["qc_score"] = pd.to_numeric(canonical["qc_score"], errors="coerce").fillna(1.0)
    canonical["qc_reason"] = canonical["qc_reason"].fillna("").astype(str)

    return canonical[CANONICAL_COLUMNS]
