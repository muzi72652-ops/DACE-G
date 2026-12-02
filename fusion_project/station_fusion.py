from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd

from fusion_project.evaluation import regression_metrics
from fusion_project.features import build_station_residual_table
from fusion_project.fusion import ResidualFusionModel


DEFAULT_FEATURE_COLUMNS = ["lat", "lon", "terrain_height"]

# --------------------------------------------------------------------------- #
# Deployment contract for predictor features (W1 / C1 · 部署契约特征审计).
#
# 背景（2026-07 独立审查 Issue 4）：旧的 feature_columns() 按"含下划线的数值列"自动吞入所有列，
# 把 *同一留出站的其他观测*(obs_disaster_*)、通量塔(flux_*)、微波辐射计(microwave_*)、QC 权重、
# 站点-格点配对量都当成了预报因子——在"向无观测网格生成连续场"的部署场景中不可得，且部分是留出站
# 自身观测(泄漏)。第一版整改用一张 *固定白名单* 兜底；本次(W1)升级为 **规则驱动的部署契约**：
# 声明部署对象 τ∈{new_grid, new_station, new_time}，由每个特征所属的 *来源类别* + τ 共同判定是否可得，
# 而不是硬编码一串列名。这样(a)未来新列自动按类别归判、(b)三种部署场景差异显式可查、(c)每次运行都能
# 导出一份"特征契约清单"(feature, 可得?, 理由)供论文与审稿核对。
#
# 部署对象语义：
#   new_grid    —— 在任意无观测格点生成连续场：只有静态地图 + 该格点 WRF 量可得。
#   new_station —— 面向一个此前无观测的新站点(LOSO 评估即模拟此场景)：与 new_grid 相同，
#                  新站点没有任何自身历史观测。
#   new_time    —— 同一批已建站的未来时刻：该站的历史观测/实测海拔此时 *可得*(非泄漏)。
# 本文只主张 τ=new_grid / new_station 两种；new_time 一并建模，供契约表对照，但不是本文结论。
# --------------------------------------------------------------------------- #

DeploymentTarget = Literal["new_grid", "new_station", "new_time"]
DEPLOYMENT_TARGETS: tuple[str, ...] = ("new_grid", "new_station", "new_time")
DEFAULT_DEPLOYMENT_TARGET: DeploymentTarget = "new_grid"

# 每个来源类别在三种部署对象下的可得性 + 判定理由（单一事实来源）。
# available 元组顺序对应 DEPLOYMENT_TARGETS = (new_grid, new_station, new_time)。
_CATEGORY_RULES: dict[str, tuple[tuple[bool, bool, bool], str]] = {
    "grid_coordinate": ((True, True, True), "Grid horizontal coordinate available at any grid cell and time step"),
    "static_terrain": ((True, True, True), "Static grid terrain attribute (elevation/slope/aspect/relief) available at any grid cell"),
    "static_surface": ((True, True, True), "Static land-use or vegetation fraction available at any grid cell"),
    "wrf_grid": ((True, True, True), "Co-simulated WRF-LES near-surface state at the target grid cell and time step"),
    "station_observation": ((False, False, True), "Contemporaneous station observation; unavailable at ungauged grid cells or held-out stations (leakage)"),
    "single_station_instrument": ((False, False, False), "Single-site specialized instrument (flux tower / microwave radiometer / wind profiler); unavailable network-wide"),
    "qc": ((False, False, False), "Observation quality-control weight or flag; unavailable at ungauged grid cells"),
    "station_grid_pairing": ((False, False, False), "Station-to-grid pairing artifact (matching distance or station-minus-grid elevation); undefined or zero on grids"),
    "grid_identity": ((False, False, False), "Grid or time index identifier (south_north / west_east / time_index); encodes location/time identity"),
    "station_elevation": ((False, False, True), "Measured station elevation; unavailable at ungauged grid cells (replaced by static DEM terrain_height)"),
    "dynamic_bl_wrf": ((False, False, False), "Derived WRF boundary-layer diagnostic excluded from default statistical predictors to prevent station-level deduplication mismatch"),
    "physics_context": ((False, False, False), "Thermodynamic state reserved solely for the explicit physics-consistency ablation loss"),
    "unknown": ((False, False, False), "Undeclared column conservatively excluded under the strict available-input allowlist"),
}

_DYNAMIC_BL_NAMES = {
    "sensible_heat_flux", "latent_heat_flux", "pblh", "vertical_velocity",
    "ust", "hfx", "lh", "qfx",
}
_HEIGHT_WIND_RE = re.compile(r"^wind_(speed|direction)_\d+m$")


def classify_feature(name: str) -> str:
    """Map a column name to its deployment-contract source category.

    The category — not a hardcoded column list — decides availability per τ, so a new
    column is judged by which physical source it comes from (see ``_CATEGORY_RULES``).
    """
    n = str(name).strip().lower()
    # 身份/索引列（位置或时刻身份=泄漏）
    if n in {"time_index", "south_north", "west_east", "grid_index", "station_index"}:
        return "grid_identity"
    # 站-格配对伪特征、重复坐标
    if (n in {"grid_match_distance_km", "station_minus_grid_elev_m",
              "station_lat", "station_lon", "grid_lat", "grid_lon"}
            or n.startswith("grid_match")):
        return "station_grid_pairing"
    # 观测 QC
    if n.startswith("qc_") or n in {"qc_weight", "qc_score", "qc_flag"}:
        return "qc"
    # 单站仪器（通量塔/微波辐射计/风廓线雷达）
    if n.startswith(("flux_", "microwave_", "radiometer_", "windprofiler_",
                     "wind_profiler_", "profiler_", "sonic_")):
        return "single_station_instrument"
    # 同站其他观测
    if n.startswith(("obs_disaster", "obs_")):
        return "station_observation"
    # 格点水平坐标
    if n in {"lat", "lon", "latitude", "longitude"}:
        return "grid_coordinate"
    # 站点实测海拔（区别于 DEM terrain_height）
    if n == "elev":
        return "station_elevation"
    # 静态地形图
    if n in {"terrain_height", "slope_degree", "aspect_degree",
             "terrain_relief_m", "local_elevation_anomaly_m"}:
        return "static_terrain"
    # 静态植被/地表
    if n in {"vegetation_fraction", "land_use_index"}:
        return "static_surface"
    # WRF 派生动态边界层量（时间错配未修，暂不纳入）—— 须在 wrf_ 前缀之前判定
    if (n in _DYNAMIC_BL_NAMES
            or n.startswith("wind_shear")
            or _HEIGHT_WIND_RE.match(n)):
        return "dynamic_bl_wrf"
    # WRF 在该格点的地面气象量（仅 wrf_les_ 前缀；裸 wrf_value/wrf_error 是基准/记账列，
    # 归 unknown 保守剔除，绝不作预报因子）
    if n.startswith("wrf_les_"):
        if n == "wrf_les_specific_humidity":
            return "physics_context"
        return "wrf_grid"
    return "unknown"


@dataclass(frozen=True)
class FeatureVerdict:
    feature: str
    category: str
    available: bool
    reason: str


def feature_contract(tau: DeploymentTarget = DEFAULT_DEPLOYMENT_TARGET) -> dict[str, bool]:
    """Per-category availability under deployment target ``tau`` (rule table)."""
    if tau not in DEPLOYMENT_TARGETS:
        raise ValueError(f"Unknown deployment target {tau!r}; expected one of {DEPLOYMENT_TARGETS}")
    idx = DEPLOYMENT_TARGETS.index(tau)
    return {cat: avail[idx] for cat, (avail, _reason) in _CATEGORY_RULES.items()}


def audit_features(
    columns: Iterable[str], tau: DeploymentTarget = DEFAULT_DEPLOYMENT_TARGET
) -> list[FeatureVerdict]:
    """Classify each column and rule whether it is deployment-available under ``tau``."""
    if tau not in DEPLOYMENT_TARGETS:
        raise ValueError(f"Unknown deployment target {tau!r}; expected one of {DEPLOYMENT_TARGETS}")
    idx = DEPLOYMENT_TARGETS.index(tau)
    verdicts = []
    for name in columns:
        category = classify_feature(name)
        available, reason = _CATEGORY_RULES[category]
        verdicts.append(FeatureVerdict(str(name), category, available[idx], reason))
    return verdicts


# Curated reference set of the columns that ARE deployment-available under the paper's
# τ (new_grid / new_station). Kept for documentation, manifests and regression tests;
# the rule table above — not this list — is the source of truth for feature selection.
DEPLOYABLE_FEATURES = [
    "lat", "lon",
    "terrain_height", "slope_degree", "aspect_degree", "terrain_relief_m",
    "local_elevation_anomaly_m",
    "vegetation_fraction", "land_use_index",
    "wrf_les_temperature", "wrf_les_relative_humidity",
    "wrf_les_station_pressure", "wrf_les_wind_speed_10min_avg",
]


@dataclass(frozen=True)
class StationFusionResult:
    comparisons: pd.DataFrame
    metrics: pd.DataFrame


def feature_columns(
    table: pd.DataFrame, tau: DeploymentTarget = DEFAULT_DEPLOYMENT_TARGET
) -> list[str]:
    """Deployment-available numeric predictors present in ``table`` under target ``tau``.

    Availability is decided by the rule-based deployment contract (``audit_features``):
    only features computable at the deployment target are returned. Any same-station
    observation, single-station instrument, QC weight, or station-grid pairing/index
    column is excluded by its source category (see ``_CATEGORY_RULES``). Column order
    follows ``table`` (deterministic; predictor order does not affect the models).
    """
    verdicts = audit_features(table.columns, tau)
    return [v.feature for v in verdicts
            if v.available and pd.api.types.is_numeric_dtype(table[v.feature])]


def build_feature_contract_frame(
    canonical_data: pd.DataFrame,
    target_variables: list[str],
    *,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
    taus: Iterable[str] = DEPLOYMENT_TARGETS,
    active_target: DeploymentTarget = DEFAULT_DEPLOYMENT_TARGET,
) -> pd.DataFrame:
    """Audit the actual residual-table columns and tabulate availability per τ.

    Produces one row per candidate column: its source category, whether it is
    deployment-available under each τ, whether it is selected as a predictor for the
    paper's active target, and the human-readable reason. This is the "feature contract
    manifest" the reviewer sees; it reflects the exact columns the models could draw on.
    """
    taus = list(taus)
    seen: dict[str, None] = {}
    for variable in target_variables:
        table = build_station_residual_table(
            canonical_data, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        if table.empty:
            continue
        for column in table.columns:
            seen.setdefault(str(column), None)
    # Non-predictor bookkeeping columns are not part of the contract question.
    bookkeeping = {
        "time_bjt", "site_id", "source", "variable", "target_variable", "unit",
        "obs_value", "wrf_value", "residual", "height_agl",
    }
    rows = []
    for column in seen:
        if column in bookkeeping:
            continue
        category = classify_feature(column)
        available, reason = _CATEGORY_RULES[category]
        row: dict[str, object] = {"feature": column, "category": category}
        for tau in taus:
            row[f"available_{tau}"] = bool(available[DEPLOYMENT_TARGETS.index(tau)])
        active_idx = DEPLOYMENT_TARGETS.index(active_target)
        row["selected_for_paper"] = bool(available[active_idx])
        row["reason"] = reason
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(
            ["selected_for_paper", "category", "feature"], ascending=[False, True, True]
        ).reset_index(drop=True)
    return frame


def split_site_lists(stations: dict) -> tuple[list[str], list[str]]:
    train_sites = []
    validation_sites = []
    for site_id, info in stations.items():
        role = info.get("role", "")
        if role == "train":
            train_sites.append(site_id)
        elif role == "validation" and info.get("use_for_wrf_pairing", True):
            validation_sites.append(site_id)
    return sorted(train_sites), sorted(validation_sites)


def run_station_residual_fusion(
    canonical_data: pd.DataFrame,
    target_variables: list[str],
    train_sites: list[str],
    validation_sites: list[str],
    model_type: str = "random_forest",
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_comparisons = []
    all_metrics = []

    for variable in target_variables:
        table = build_station_residual_table(
            canonical_data, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        if table.empty:
            continue

        train = table[table["site_id"].isin(train_sites)].copy()
        validation = table[table["site_id"].isin(validation_sites)].copy()
        if train.empty or validation.empty:
            continue

        cols = feature_columns(table)
        if not cols:
            cols = ["wrf_value"]
            train["wrf_value"] = pd.to_numeric(train["wrf_value"], errors="coerce")
            validation["wrf_value"] = pd.to_numeric(validation["wrf_value"], errors="coerce")

        model = ResidualFusionModel(variable, model_type=model_type)
        model.fit(train[cols], train["obs_value"], train["wrf_value"], sample_weight=train.get("qc_weight"))

        for split_name, split_df in [("train", train), ("validation", validation)]:
            predicted = model.predict(split_df[cols], split_df["wrf_value"])
            base_columns = [
                column
                for column in [
                    "time_bjt",
                    "site_id",
                    "lat",
                    "lon",
                    "elev",
                    "terrain_height",
                    "vegetation_fraction",
                    "wind_shear_0_1000m",
                    "pblh",
                    "target_variable",
                    "obs_value",
                    "wrf_value",
                    "qc_weight",
                ]
                if column in split_df.columns
            ]
            comparison = split_df[base_columns].reset_index(drop=True)
            comparison["fusion_value"] = predicted["fusion_value"].values
            comparison["residual_pred"] = predicted["residual_pred"].values
            comparison["uncertainty"] = predicted["uncertainty"].values
            comparison["model_type"] = model_type
            comparison["wrf_error"] = comparison["wrf_value"] - comparison["obs_value"]
            comparison["fusion_error"] = comparison["fusion_value"] - comparison["obs_value"]
            comparison["split"] = split_name
            all_comparisons.append(comparison)

            metrics = regression_metrics(
                comparison["obs_value"],
                comparison["wrf_value"],
                comparison["fusion_value"],
            )
            metrics["target_variable"] = variable
            metrics["split"] = split_name
            metrics["model_type"] = model_type
            metrics["sample_count"] = len(comparison)
            all_metrics.append(metrics)

    comparisons_df = pd.concat(all_comparisons, ignore_index=True) if all_comparisons else pd.DataFrame()
    metrics_df = pd.DataFrame(all_metrics)
    if not metrics_df.empty:
        ordered = ["target_variable", "split", "model_type", "sample_count"] + [
            col for col in metrics_df.columns if col not in {"target_variable", "split", "model_type", "sample_count"}
        ]
        metrics_df = metrics_df[ordered]
    return comparisons_df, metrics_df


def run_station_model_suite(
    canonical_data: pd.DataFrame,
    target_variables: list[str],
    train_sites: list[str],
    validation_sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
    variable_model_overrides: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = model_types or ["random_forest", "mean", "passthrough"]
    candidate_comparisons = []
    candidate_metrics = []

    for model_type in candidates:
        comparisons, metrics = run_station_residual_fusion(
            canonical_data,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
            model_type=model_type,
            station_features=station_features,
            snap_minutes=snap_minutes,
        )
        if not comparisons.empty:
            candidate_comparisons.append(comparisons)
        if not metrics.empty:
            candidate_metrics.append(metrics)

    if not candidate_metrics:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    metrics_df = pd.concat(candidate_metrics, ignore_index=True)
    comparisons_df = pd.concat(candidate_comparisons, ignore_index=True) if candidate_comparisons else pd.DataFrame()
    validation = metrics_df[metrics_df["split"] == "validation"].copy()
    if validation.empty:
        validation = metrics_df.copy()
    # Variables whose model is pinned by configuration skip the contest entirely.
    # Nested cross-validation shows pressure is made worse by any learned correction
    # (docs/nested_cv_results.md), so leaving it to a per-fold argmin is not defensible.
    overrides = dict(variable_model_overrides or {})
    contested = validation[~validation["target_variable"].isin(overrides)]
    idx = list(contested.groupby("target_variable")["fusion_rmse"].idxmin()) if not contested.empty else []
    for variable, forced in overrides.items():
        forced_rows = validation[
            validation["target_variable"].eq(variable) & validation["model_type"].eq(forced)
        ]
        if not forced_rows.empty:
            idx.append(forced_rows.index[0])
    selection = validation.loc[idx, ["target_variable", "model_type", "fusion_rmse", "wrf_rmse"]].copy()
    selection = selection.rename(
        columns={
            "model_type": "selected_model",
            "fusion_rmse": "selected_rmse",
            "wrf_rmse": "wrf_rmse",
        }
    ).reset_index(drop=True)

    chosen = comparisons_df.merge(
        selection[["target_variable", "selected_model"]],
        left_on=["target_variable", "model_type"],
        right_on=["target_variable", "selected_model"],
        how="inner",
    ).drop(columns=["selected_model"])
    chosen_metrics = metrics_df.merge(
        selection[["target_variable", "selected_model"]],
        left_on=["target_variable", "model_type"],
        right_on=["target_variable", "selected_model"],
        how="inner",
    ).drop(columns=["selected_model"])
    return chosen.reset_index(drop=True), chosen_metrics.reset_index(drop=True), selection
