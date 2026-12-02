from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from fusion_project.evaluation import regression_metrics
from fusion_project.features import build_station_residual_table
from fusion_project.fusion import ResidualFusionModel
from fusion_project.station_fusion import feature_columns


DEFAULT_STABILITY_MODELS = ["mean", "passthrough"]


def _fit_and_score_split(
    table: pd.DataFrame,
    *,
    variable: str,
    train_mask: pd.Series,
    validation_mask: pd.Series,
    model_types: Iterable[str],
    fold_type: str,
    fold_id: str,
    heldout: str,
) -> list[dict]:
    train = table[train_mask].copy()
    validation = table[validation_mask].copy()
    if train.empty or validation.empty:
        return []
    train = train.dropna(subset=["obs_value", "wrf_value"])
    validation = validation.dropna(subset=["obs_value", "wrf_value"])
    if train.empty or validation.empty:
        return []

    cols = feature_columns(table)
    if not cols:
        cols = ["wrf_value"]
        train["wrf_value"] = pd.to_numeric(train["wrf_value"], errors="coerce")
        validation["wrf_value"] = pd.to_numeric(validation["wrf_value"], errors="coerce")

    candidate_rows = []
    for model_type in model_types:
        model = ResidualFusionModel(variable, model_type=model_type)
        model.fit(train[cols], train["obs_value"], train["wrf_value"], sample_weight=train.get("qc_weight"))
        predicted = model.predict(validation[cols], validation["wrf_value"])
        scoring = pd.DataFrame(
            {
                "obs_value": validation["obs_value"].reset_index(drop=True),
                "wrf_value": validation["wrf_value"].reset_index(drop=True),
                "fusion_value": predicted["fusion_value"].reset_index(drop=True),
            }
        ).dropna()
        if scoring.empty:
            continue
        metrics = regression_metrics(scoring["obs_value"], scoring["wrf_value"], scoring["fusion_value"])
        wrf_rmse = float(metrics.get("wrf_rmse", np.nan))
        fusion_rmse = float(metrics.get("fusion_rmse", np.nan))
        candidate_rows.append(
            {
                "fold_type": fold_type,
                "fold_id": fold_id,
                "heldout": heldout,
                "target_variable": variable,
                "model_type": model_type,
                "train_sample_count": int(len(train)),
                "validation_sample_count": int(len(validation)),
                "wrf_rmse": wrf_rmse,
                "fusion_rmse": fusion_rmse,
                "rmse_reduction": wrf_rmse - fusion_rmse,
                "rmse_reduction_pct": ((wrf_rmse - fusion_rmse) / wrf_rmse * 100.0) if wrf_rmse else np.nan,
                "wrf_mae": metrics.get("wrf_mae"),
                "fusion_mae": metrics.get("fusion_mae"),
                "wrf_bias": metrics.get("wrf_bias"),
                "fusion_bias": metrics.get("fusion_bias"),
                "status": "evaluated",
            }
        )
    if not candidate_rows:
        return []
    best = min(candidate_rows, key=lambda row: row["fusion_rmse"] if pd.notna(row["fusion_rmse"]) else np.inf)
    best["selected_for_fold"] = True
    for row in candidate_rows:
        row.setdefault("selected_for_fold", False)
    return candidate_rows


def run_station_leave_one_validation(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    candidate_sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    max_sites: int | None = None,
) -> pd.DataFrame:
    selected_sites = sorted({str(site) for site in candidate_sites})
    if max_sites:
        selected_sites = selected_sites[: int(max_sites)]
    rows = []
    for variable in target_variables:
        table = build_station_residual_table(canonical_data, variable, station_features=station_features)
        if table.empty:
            continue
        available_sites = set(table["site_id"].astype(str))
        for site_id in selected_sites:
            if site_id not in available_sites:
                continue
            validation_mask = table["site_id"].astype(str).eq(site_id)
            train_mask = ~validation_mask
            rows.extend(
                _fit_and_score_split(
                    table,
                    variable=variable,
                    train_mask=train_mask,
                    validation_mask=validation_mask,
                    model_types=model_types or DEFAULT_STABILITY_MODELS,
                    fold_type="leave_one_station",
                    fold_id=f"site_{site_id}",
                    heldout=site_id,
                )
            )
    return pd.DataFrame(rows)


def run_time_block_validation(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    block_count: int = 3,
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    for variable in target_variables:
        table = build_station_residual_table(canonical_data, variable, station_features=station_features)
        if table.empty:
            continue
        table = table.copy()
        table["time_bjt"] = pd.to_datetime(table["time_bjt"], errors="coerce")
        times = pd.Series(table["time_bjt"].dropna().sort_values().unique())
        if len(times) < 2:
            continue
        blocks = np.array_split(times.to_numpy(), max(1, int(block_count)))
        for index, block in enumerate(blocks, start=1):
            if len(block) == 0:
                continue
            validation_times = set(pd.to_datetime(block))
            validation_mask = table["time_bjt"].isin(validation_times)
            train_mask = ~validation_mask
            start = pd.Timestamp(min(validation_times)).strftime("%Y%m%d%H%M")
            end = pd.Timestamp(max(validation_times)).strftime("%Y%m%d%H%M")
            rows.extend(
                _fit_and_score_split(
                    table,
                    variable=variable,
                    train_mask=train_mask,
                    validation_mask=validation_mask,
                    model_types=model_types or DEFAULT_STABILITY_MODELS,
                    fold_type="time_block",
                    fold_id=f"block_{index}",
                    heldout=f"{start}_{end}",
                )
            )
    return pd.DataFrame(rows)


def build_stability_validation_metrics(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    candidate_sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    time_blocks: int = 3,
    max_leave_one_sites: int | None = None,
) -> pd.DataFrame:
    station_metrics = run_station_leave_one_validation(
        canonical_data,
        target_variables=target_variables,
        candidate_sites=candidate_sites,
        model_types=model_types,
        station_features=station_features,
        max_sites=max_leave_one_sites,
    )
    time_metrics = run_time_block_validation(
        canonical_data,
        target_variables=target_variables,
        block_count=time_blocks,
        model_types=model_types,
        station_features=station_features,
    )
    frames = [frame for frame in [station_metrics, time_metrics] if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_stability_validation_metrics(metrics: pd.DataFrame, output_dir: Path | str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "stability_validation_metrics.csv"
    metrics.to_csv(path, index=False, encoding="utf-8-sig")
    return path
