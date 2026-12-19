"""Feature importance extraction and visualisation for the residual fusion models.

Extracts RandomForest feature_importances_ and (optionally) SHAP values,
writes CSV tables and generates publication-quality bar charts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FEATURE_LABELS_ZH = {
    "lat": "纬度",
    "lon": "经度",
    "elev": "海拔",
    "qc_weight": "QC 权重",
    "terrain_height": "地形高度",
    "slope_degree": "坡度",
    "aspect_degree": "坡向",
    "terrain_relief_m": "地形起伏",
    "local_elevation_anomaly_m": "局地高程异常",
    "vegetation_fraction": "植被覆盖度",
    "land_use_index": "土地利用类型",
    "wind_shear_0_1000m": "0-1000m 风切变",
    "wind_shear_abs_0_1000m": "低空风切变强度",
    "pblh": "边界层高度",
    "sensible_heat_flux": "感热通量",
    "latent_heat_flux": "潜热通量",
    "friction_velocity": "摩擦速度",
    "moisture_flux": "水汽通量",
    "wrf_value": "WRF背景值",
    "wind_shear_0_300m": "0-300m 风切变",
    "vertical_velocity_0_1000m_mean": "0-1000m 平均垂直速度",
}


def _label_zh(name: str) -> str:
    return FEATURE_LABELS_ZH.get(name, name)


def extract_feature_importance(trained_models: dict[str, dict]) -> pd.DataFrame:
    """Extract Gini feature importance from all trained RandomForest models.

    Parameters
    ----------
    trained_models : dict
        Output of ``train_final_station_models()``:
        {variable: {"model": ResidualFusionModel, "metadata": dict}}

    Returns
    -------
    pd.DataFrame with columns: target_variable, feature, feature_zh, importance
    """
    rows = []
    for variable, artifact in trained_models.items():
        model = artifact.get("model")
        if model is None:
            continue
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            continue
        total = sum(importances.values())
        for feature, importance in sorted(importances.items(), key=lambda x: -x[1]):
            rows.append(
                {
                    "target_variable": variable,
                    "feature": feature,
                    "feature_zh": _label_zh(feature),
                    "importance": importance,
                    "importance_pct": importance / total * 100.0 if total > 0 else 0.0,
                }
            )
    return pd.DataFrame(rows)


def write_feature_importance(trained_models: dict[str, dict], output_dir: Path | str) -> dict:
    """Generate feature_importance.csv and per-variable bar charts.

    Returns dict with keys: csv, figures (list of Path).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = extract_feature_importance(trained_models)
    csv_path = output_dir / "feature_importance.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    figure_paths = []
    if df.empty or "target_variable" not in df.columns:
        return {"csv": csv_path, "figures": figure_paths}
    for variable in df["target_variable"].unique():
        var_df = df[df["target_variable"].eq(variable)].head(20)
        if var_df.empty:
            continue
        path = figures_dir / f"feature_importance_{variable}.png"
        _plot_importance_bar(var_df, variable, path)
        figure_paths.append(path)

    return {"csv": csv_path, "figures": figure_paths}


def _variable_label(variable: str) -> str:
    mapping = {
        "temperature": "温度",
        "relative_humidity": "相对湿度",
        "station_pressure": "气压",
        "wind_speed_10min_avg": "10分钟平均风速",
    }
    return mapping.get(variable, variable)


def _plot_importance_bar(df: pd.DataFrame, variable: str, path: Path) -> None:
    """Plot a horizontal bar chart of feature importance."""
    data = df.sort_values("importance", ascending=True)
    features = [_label_zh(f) for f in data["feature"]]
    importances = data["importance"].values

    fig, ax = plt.subplots(figsize=(8, max(3.5, len(features) * 0.35)), dpi=150)
    max_imp = float(np.max(importances)) if len(importances) > 0 else 1.0
    colors = plt.cm.Blues(0.3 + 0.7 * importances / max(max_imp, 1e-9))
    ax.barh(features, importances, color=colors, edgecolor="0.3", linewidth=0.5)
    ax.set_xlabel("特征重要性（Gini importance）")
    ax.set_title(f"{_variable_label(variable)} — 残差融合模型特征重要性")
    ax.grid(axis="x", alpha=0.25)

    for bar, value in zip(ax.patches, importances):
        ax.text(bar.get_width() + max_imp * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}", va="center", fontsize=8, color="0.2")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
