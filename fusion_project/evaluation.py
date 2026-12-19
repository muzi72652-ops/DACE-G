from __future__ import annotations

import numpy as np
import pandas as pd


def _rmse(error: pd.Series) -> float:
    return float(np.sqrt(np.nanmean(np.square(error))))


def _mae(error: pd.Series) -> float:
    return float(np.nanmean(np.abs(error)))


def _bias(error: pd.Series) -> float:
    return float(np.nanmean(error))


def _r2(obs: pd.Series, pred: pd.Series) -> float:
    obs = pd.Series(obs, dtype=float)
    pred = pd.Series(pred, dtype=float)
    valid = ~(obs.isna() | pred.isna())
    if valid.sum() < 2:
        return float("nan")
    ss_res = float(np.sum((obs[valid] - pred[valid]) ** 2))
    ss_tot = float(np.sum((obs[valid] - obs[valid].mean()) ** 2))
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def regression_metrics(obs, wrf, fusion) -> dict[str, float]:
    obs = pd.Series(obs, dtype=float)
    wrf = pd.Series(wrf, dtype=float)
    fusion = pd.Series(fusion, dtype=float)
    wrf_error = wrf - obs
    fusion_error = fusion - obs
    return {
        "wrf_rmse": _rmse(wrf_error),
        "wrf_mae": _mae(wrf_error),
        "wrf_bias": _bias(wrf_error),
        "wrf_r2": _r2(obs, wrf),
        "fusion_rmse": _rmse(fusion_error),
        "fusion_mae": _mae(fusion_error),
        "fusion_bias": _bias(fusion_error),
        "fusion_r2": _r2(obs, fusion),
    }
