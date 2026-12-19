from __future__ import annotations

import pandas as pd

from fusion_project.canonical import QC_ERROR, ensure_canonical_columns


# Records above this height are vertical-profile samples. The surface wide table keys on
# (time, site) only, so leaving them in makes pivot_table average every level of a
# profile into one number -- a 150 m to 10 km column mean that means nothing physically.
# Profiles belong in vertical_profiles.py instead.
SURFACE_MAX_HEIGHT_AGL_M = 10.0


def canonical_to_wide(
    df: pd.DataFrame,
    min_qc_score: float = 0.0,
    max_height_agl: float | None = SURFACE_MAX_HEIGHT_AGL_M,
    snap_minutes: float | None = None,
) -> pd.DataFrame:
    """Pivot the canonical long table to one row per (time, site).

    ``snap_minutes`` rounds timestamps to a common grid before the pivot. Sources run on
    different clocks -- national stations report every minute, automatic stations every
    five, WRF_LES_256 every six -- and an exact-time join only pairs them where the clocks
    happen to coincide, which for 5-minute observations against 6-minute model output is
    twice an hour. That silently discards about 80% of the automatic-station record, and
    those are the validation stations.
    """
    canonical = ensure_canonical_columns(df)
    usable = canonical[(canonical["qc_flag"] != QC_ERROR) & (canonical["qc_score"] >= min_qc_score)].copy()
    if max_height_agl is not None and not usable.empty:
        heights = pd.to_numeric(usable["height_agl"], errors="coerce").fillna(0.0)
        is_profile = usable["variable"].astype(str).str.endswith("_profile")
        usable = usable[(heights <= max_height_agl) & ~is_profile]
    if snap_minutes and not usable.empty:
        usable["time_bjt"] = pd.to_datetime(usable["time_bjt"], errors="coerce").dt.round(
            f"{int(round(float(snap_minutes) * 60))}s"
        )
    if usable.empty:
        return pd.DataFrame()
    usable["feature_name"] = usable["source"].astype(str) + "_" + usable["variable"].astype(str)
    index_cols = ["time_bjt", "site_id"]
    values = usable.pivot_table(
        index=index_cols,
        columns="feature_name",
        values="value",
        aggfunc="mean",
    ).reset_index()
    metadata = (
        usable.groupby(index_cols, dropna=False)
        .agg(
            lat=("lat", "first"),
            lon=("lon", "first"),
            elev=("elev", "first"),
            qc_weight=("qc_score", "mean"),
        )
        .reset_index()
    )
    return metadata.merge(values, on=index_cols, how="left")


def build_station_residual_table(
    df: pd.DataFrame,
    target_variable: str,
    obs_source: str = "obs_disaster",
    wrf_source: str = "wrf_les",
    min_qc_score: float = 0.0,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
) -> pd.DataFrame:
    canonical = ensure_canonical_columns(df)
    if snap_minutes:
        canonical = canonical.copy()
        canonical["time_bjt"] = pd.to_datetime(canonical["time_bjt"], errors="coerce").dt.round(
            f"{int(round(float(snap_minutes) * 60))}s"
        )
    wide = canonical_to_wide(df, min_qc_score=min_qc_score, snap_minutes=snap_minutes)
    if wide.empty:
        return pd.DataFrame()

    obs_col = f"{obs_source}_{target_variable}"
    wrf_col = f"{wrf_source}_{target_variable}"
    if obs_col not in wide.columns or wrf_col not in wide.columns:
        return pd.DataFrame()

    table = wide.dropna(subset=[obs_col, wrf_col]).copy()
    table = table.rename(columns={obs_col: "obs_value", wrf_col: "wrf_value"})
    obs_weights = (
        canonical[
            canonical["source"].eq(obs_source)
            & canonical["variable"].eq(target_variable)
            & canonical["qc_flag"].ne(QC_ERROR)
        ]
        .groupby(["time_bjt", "site_id"], dropna=False)["qc_score"]
        .mean()
        .rename("target_qc_weight")
        .reset_index()
    )
    table = table.merge(obs_weights, on=["time_bjt", "site_id"], how="left")
    table["qc_weight"] = table["target_qc_weight"].fillna(table["qc_weight"])
    table = table.drop(columns=["target_qc_weight"])
    if station_features is not None and not station_features.empty and "site_id" in station_features:
        feature_frame = station_features.copy()
        numeric_columns = [
            column
            for column in feature_frame.columns
            if column == "site_id" or pd.api.types.is_numeric_dtype(feature_frame[column])
        ]
        feature_frame = feature_frame[numeric_columns]
        # §三.3 修复：station_features 按 site_id 合并，只有*每站唯一值*的真静态特征(地形/植被)才安全。
        # 时间变化的列(如 WRF 派生的边界层量 HFX/UST/风切变)若这样合并，会被冻结为首时次值并当成
        # 48h 不变——这是审查指出的时间错配 bug。此处**丢弃**这类随时间变化的列(而非静默冻结)；它们
        # 若要用，必须按 [time_bjt, site_id] 时间键单独对齐。当前部署白名单也不含它们。
        nun = feature_frame.groupby("site_id").nunique(dropna=False)
        static_cols = ["site_id"] + [
            c for c in feature_frame.columns
            if c != "site_id" and (c not in nun.columns or int(nun[c].max()) <= 1)
        ]
        dropped = [c for c in feature_frame.columns if c not in static_cols and c != "site_id"]
        if dropped:
            import warnings
            warnings.warn(f"station_features 中随时间变化的列已丢弃(避免 site_id 合并的时间错配): {dropped}")
        feature_frame = feature_frame[static_cols].drop_duplicates(subset=["site_id"])
        merge_columns = [column for column in feature_frame.columns if column not in table.columns or column == "site_id"]
        table = table.merge(feature_frame[merge_columns], on="site_id", how="left")
    table["target_variable"] = target_variable
    table["residual"] = table["obs_value"] - table["wrf_value"]
    return table.reset_index(drop=True)
