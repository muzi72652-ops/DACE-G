from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


VARIABLE_LABELS = {
    "temperature": "温度",
    "relative_humidity": "相对湿度",
    "station_pressure": "气压",
    "wind_speed_10min_avg": "10分钟平均风速",
}


def _label(variable: str) -> str:
    return VARIABLE_LABELS.get(variable, variable)


def add_recommended_estimate(comparisons: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    enriched = comparisons.copy()
    if enriched.empty or metrics.empty:
        return enriched

    validation = metrics[metrics["split"] == "validation"].copy()
    if validation.empty:
        validation = metrics.copy()
    use_fusion = {
        row["target_variable"]: row["fusion_rmse"] <= row["wrf_rmse"]
        for _, row in validation.iterrows()
        if pd.notna(row.get("fusion_rmse")) and pd.notna(row.get("wrf_rmse"))
    }

    enriched["recommended_source"] = enriched["target_variable"].map(lambda variable: "fusion" if use_fusion.get(variable, True) else "wrf")
    enriched["recommended_value"] = enriched.apply(
        lambda row: row["fusion_value"] if row["recommended_source"] == "fusion" else row["wrf_value"],
        axis=1,
    )
    if "obs_value" in enriched.columns:
        enriched["recommended_error"] = enriched["recommended_value"] - enriched["obs_value"]
    return enriched


def create_paper_outputs(
    comparisons: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path | str,
    grouped_metrics: pd.DataFrame | None = None,
) -> dict:
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    figures = []
    if not metrics.empty:
        figures.append(plot_rmse_bars(metrics, figures_dir / "fig_rmse_comparison.png"))
    if not comparisons.empty:
        figures.append(plot_obs_scatter(comparisons, figures_dir / "fig_obs_wrf_fusion_scatter.png"))
        figures.extend(plot_validation_timeseries(comparisons, figures_dir))

    summary = write_chinese_summary(comparisons, metrics, output_dir / "融合实验总结.md", grouped_metrics=grouped_metrics)
    return {"summary": summary, "figures": [path for path in figures if path is not None]}


def _rmse_from_error(error: pd.Series) -> float:
    values = pd.to_numeric(error, errors="coerce")
    return float(np.sqrt(np.nanmean(np.square(values))))


def _group_labels(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.dropna()
    labels = pd.Series(index=values.index, dtype=object)
    if valid.empty:
        return labels
    try:
        grouped = pd.qcut(valid, q=3, labels=["low", "middle", "high"], duplicates="drop")
        labels.loc[grouped.index] = grouped.astype(str)
    except ValueError:
        median = float(valid.median())
        labels.loc[valid.index] = np.where(valid <= median, "low", "high")
    return labels


def write_grouped_validation_metrics(comparisons: pd.DataFrame, output_dir: Path | str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "grouped_validation_metrics.csv"
    columns = [
        "group_feature",
        "group_feature_zh",
        "group_label",
        "target_variable",
        "sample_count",
        "feature_mean",
        "wrf_rmse",
        "fusion_rmse",
        "rmse_reduction",
        "rmse_reduction_pct",
    ]
    required = {"target_variable", "obs_value", "wrf_value", "fusion_value"}
    if comparisons.empty or not required.issubset(comparisons.columns):
        pd.DataFrame(columns=columns).to_csv(path, index=False, encoding="utf-8-sig")
        return path

    data = comparisons.copy()
    if "split" in data:
        validation = data[data["split"].eq("validation")].copy()
        if not validation.empty:
            data = validation
    if "wind_shear_0_1000m" in data:
        data["wind_shear_abs_0_1000m"] = pd.to_numeric(data["wind_shear_0_1000m"], errors="coerce").abs()

    feature_labels = {
        "terrain_height": "地形高度",
        "vegetation_fraction": "植被覆盖度",
        "wind_shear_abs_0_1000m": "低空风切变强度",
    }
    rows = []
    for feature, feature_label in feature_labels.items():
        if feature not in data:
            continue
        grouped_data = data.copy()
        grouped_data["group_label"] = _group_labels(grouped_data[feature])
        grouped_data = grouped_data.dropna(subset=["group_label", feature, "obs_value", "wrf_value", "fusion_value"])
        for (variable, label), group in grouped_data.groupby(["target_variable", "group_label"], dropna=False):
            if len(group) < 2:
                continue
            wrf_error = pd.to_numeric(group["wrf_value"], errors="coerce") - pd.to_numeric(group["obs_value"], errors="coerce")
            fusion_error = pd.to_numeric(group["fusion_value"], errors="coerce") - pd.to_numeric(group["obs_value"], errors="coerce")
            wrf_rmse = _rmse_from_error(wrf_error)
            fusion_rmse = _rmse_from_error(fusion_error)
            rows.append(
                {
                    "group_feature": feature,
                    "group_feature_zh": feature_label,
                    "group_label": label,
                    "target_variable": variable,
                    "sample_count": int(len(group)),
                    "feature_mean": float(pd.to_numeric(group[feature], errors="coerce").mean()),
                    "wrf_rmse": wrf_rmse,
                    "fusion_rmse": fusion_rmse,
                    "rmse_reduction": wrf_rmse - fusion_rmse,
                    "rmse_reduction_pct": float((wrf_rmse - fusion_rmse) / wrf_rmse * 100.0) if wrf_rmse > 0 else np.nan,
                }
            )
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def create_field_figures(surface, volume, output_dir: Path | str, *, variables: list[str], stations: dict | None = None) -> dict:
    output_dir = Path(output_dir)
    maps_dir = output_dir / "maps"
    vertical_dir = output_dir / "vertical"
    maps_dir.mkdir(parents=True, exist_ok=True)
    vertical_dir.mkdir(parents=True, exist_ok=True)
    map_paths = []
    vertical_paths = []
    for variable in variables:
        required = [f"{variable}_wrf", f"{variable}_fusion", f"{variable}_increment", f"{variable}_uncertainty"]
        if all(name in surface for name in required):
            map_paths.append(plot_surface_field_quad(surface, variable, maps_dir / f"map_{variable}_quad.png", stations=stations))
        if f"{variable}_fusion" in volume:
            vertical_paths.append(plot_vertical_section(volume, variable, vertical_dir / f"vertical_{variable}_section.png"))
    return {"maps": [path for path in map_paths if path is not None], "vertical": [path for path in vertical_paths if path is not None]}


def _field_values(dataset, name: str) -> np.ndarray:
    data = dataset[name]
    if "Time" in data.dims:
        data = data.isel(Time=0)
    return np.asarray(data.values, dtype=float)


def plot_surface_field_quad(surface, variable: str, path: Path, stations: dict | None = None) -> Path:
    lon = _field_values(surface, "lon")
    lat = _field_values(surface, "lat")
    panels = [
        (f"{variable}_wrf", "WRF原场"),
        (f"{variable}_fusion", "融合场"),
        (f"{variable}_increment", "修正增量"),
        (f"{variable}_uncertainty", "不确定性"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
    for ax, (name, title) in zip(axes.ravel(), panels):
        values = _field_values(surface, name)
        try:
            mesh = ax.tricontourf(lon.ravel(), lat.ravel(), values.ravel(), levels=18)
        except Exception:
            mesh = ax.scatter(lon.ravel(), lat.ravel(), c=values.ravel(), s=3)
        if "terrain_height" in surface:
            terrain = _field_values(surface, "terrain_height")
            try:
                ax.tricontour(lon.ravel(), lat.ravel(), terrain.ravel(), colors="k", alpha=0.25, linewidths=0.6)
            except Exception:
                pass
        if stations:
            for site_id, info in stations.items():
                if info.get("lat") is None or info.get("lon") is None:
                    continue
                marker = "^" if info.get("role") == "validation" else "o"
                ax.scatter(info["lon"], info["lat"], s=20, c="white", edgecolors="black", marker=marker, linewidths=0.5)
        ax.set_title(title)
        ax.set_xlabel("经度")
        ax.set_ylabel("纬度")
        fig.colorbar(mesh, ax=ax, shrink=0.82)
    fig.suptitle(f"{_label(variable)} 空间场对比")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_vertical_section(volume, variable: str, path: Path) -> Path:
    data = volume[f"{variable}_fusion"].isel(Time=0)
    mid = int(data.sizes["south_north"] // 2)
    section = np.asarray(data.isel(south_north=mid).values, dtype=float)
    heights = np.asarray(volume["height_agl"].values, dtype=float)
    if "lon" in volume:
        x = np.asarray(volume["lon"].isel(south_north=mid).values, dtype=float)
        xlabel = "经度"
    else:
        x = np.arange(section.shape[1])
        xlabel = "网格列"
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    mesh = ax.contourf(x, heights, section, levels=14)
    ax.set_title(f"{_label(variable)} 0-3 km 垂直剖面")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("距地高度 m")
    fig.colorbar(mesh, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def write_project_audit(metrics: pd.DataFrame, model_selection: pd.DataFrame, path: Path | str) -> Path:
    path = Path(path)
    validation = metrics[metrics["split"] == "validation"].copy() if not metrics.empty and "split" in metrics else metrics.copy()
    lines = [
        "# 项目不足与后续优化清单",
        "",
        "本清单根据当前一次全流程运行自动生成，用于提醒论文写作和下一轮实验中需要重点处理的问题。",
        "",
        "## 当前不足",
        "",
    ]
    if validation.empty:
        lines.append("- 暂未生成验证集指标，需要优先检查观测与 WRF 的时间、站点、变量交集。")
    else:
        weak = validation[validation["fusion_rmse"] > validation["wrf_rmse"]].copy()
        if weak.empty:
            lines.append("- 当前验证集上各变量融合 RMSE 均未劣于 WRF，但仍需增加更长时段和盲站验证。")
        else:
            for _, row in weak.iterrows():
                lines.append(
                    f"- `{row['target_variable']}` 融合 RMSE={row['fusion_rmse']:.3f}，WRF RMSE={row['wrf_rmse']:.3f}，说明残差模型暂不稳定。"
                )
    if model_selection is not None and not model_selection.empty:
        lines.extend(["", "## 模型选择", ""])
        for _, row in model_selection.iterrows():
            lines.append(f"- `{row['target_variable']}` 当前选择 `{row['selected_model']}`。")

    lines.extend(
        [
            "",
            "## 后续优化",
            "",
            "1. 对气压变量单独建模，优先加入海拔差、温度廓线和气压垂直订正。",
            "2. 扩增更多 WRF 时段和对应观测，复用当前工作流做多时段泛化验证。",
            "3. 对风廓线、微波辐射计、通量和三维超声风进行独立的观测算子消融实验。",
            "4. 微波辐射计需在匹配时段单独评估温湿廓线贡献后重新启用。",
            "5. 保留缺测、尖峰、偏移、重放数据等安全扰动接口，作为第二篇模型安全论文的数据基础。",
            "",
            "## 已完成的优化",
            "",
            "- 时间过滤已统一应用于 OBS、WRF 和辅助设备数据。",
            "- 场生成匹配窗口已参数化（默认 31 min，可通过 YAML 配置）。",
            "- 特征重要性分析已实现（RandomForest 模型输出 Gini importance + 图表）。",
            "- 代码去重（field_generation / boundary_layer_features 共享 wrf_utils）。",
            "- 性能优化（地形起伏 / 站点增量网格 / 垂直插值向量化）。",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def plot_rmse_bars(metrics: pd.DataFrame, path: Path) -> Path:
    validation = metrics[metrics["split"] == "validation"].copy()
    if validation.empty:
        validation = metrics.copy()
    validation["变量"] = validation["target_variable"].map(_label)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    x = range(len(validation))
    ax.bar([i - 0.18 for i in x], validation["wrf_rmse"], width=0.36, label="WRF原始")
    ax.bar([i + 0.18 for i in x], validation["fusion_rmse"], width=0.36, label="融合后")
    ax.set_xticks(list(x))
    ax.set_xticklabels(validation["变量"], rotation=15, ha="right")
    ax.set_ylabel("RMSE（相对观测真值）")
    ax.set_title("验证集 WRF 与融合结果误差对比")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_obs_scatter(comparisons: pd.DataFrame, path: Path) -> Path:
    validation = comparisons[comparisons["split"] == "validation"].copy()
    if validation.empty:
        validation = comparisons.copy()
    variables = list(validation["target_variable"].dropna().unique())
    if not variables:
        return None

    fig, axes = plt.subplots(1, len(variables), figsize=(5 * len(variables), 4.5), dpi=150)
    if len(variables) == 1:
        axes = [axes]
    for ax, variable in zip(axes, variables):
        data = validation[validation["target_variable"] == variable]
        ax.scatter(data["obs_value"], data["wrf_value"], s=12, alpha=0.45, label="WRF")
        ax.scatter(data["obs_value"], data["fusion_value"], s=12, alpha=0.45, label="融合")
        low = min(data["obs_value"].min(), data["wrf_value"].min(), data["fusion_value"].min())
        high = max(data["obs_value"].max(), data["wrf_value"].max(), data["fusion_value"].max())
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_title(_label(variable))
        ax.set_xlabel("观测真值")
        ax.set_ylabel("估计值")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("验证集观测真值与 WRF/融合结果散点对比")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_validation_timeseries(comparisons: pd.DataFrame, output_dir: Path) -> list[Path]:
    validation = comparisons[comparisons["split"] == "validation"].copy()
    if validation.empty:
        return []
    validation["time_bjt"] = pd.to_datetime(validation["time_bjt"])
    paths = []
    for variable in validation["target_variable"].dropna().unique():
        data = validation[validation["target_variable"] == variable]
        site_counts = data.groupby("site_id").size().sort_values(ascending=False)
        if site_counts.empty:
            continue
        site_id = site_counts.index[0]
        site_data = data[data["site_id"] == site_id].sort_values("time_bjt")
        path = output_dir / f"fig_timeseries_{variable}_{site_id}.png"
        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
        ax.plot(site_data["time_bjt"], site_data["obs_value"], "k-", label="观测真值", linewidth=2)
        ax.plot(site_data["time_bjt"], site_data["wrf_value"], "b--", label="WRF原始")
        ax.plot(site_data["time_bjt"], site_data["fusion_value"], "r-", label="融合后")
        ax.set_title(f"{site_id} 验证站 {_label(variable)} 时序对比")
        ax.set_xlabel("北京时间")
        ax.set_ylabel(_label(variable))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def write_chinese_summary(
    comparisons: pd.DataFrame,
    metrics: pd.DataFrame,
    path: Path,
    grouped_metrics: pd.DataFrame | None = None,
) -> Path:
    lines = [
        "# 融合实验总结",
        "",
        "本报告以观测数据为真值，对比 WRF 原始模拟结果和残差融合后的结果。",
        "",
    ]
    if metrics.empty:
        lines.append("本次运行没有生成有效指标，请检查观测与 WRF 的时间、站点和变量交集。")
    else:
        lines.extend(["## 验证集核心指标", ""])
        validation = metrics[metrics["split"] == "validation"].copy()
        if validation.empty:
            validation = metrics.copy()
        for _, row in validation.iterrows():
            variable = row["target_variable"]
            wrf_rmse = row.get("wrf_rmse")
            fusion_rmse = row.get("fusion_rmse")
            delta = wrf_rmse - fusion_rmse
            if abs(delta) < 1e-9:
                direction = "持平"
            else:
                direction = "改善" if delta > 0 else "变差"
            lines.append(
                f"- {_label(variable)}：WRF RMSE={wrf_rmse:.3f}，融合 RMSE={fusion_rmse:.3f}，{direction} {abs(delta):.3f}。"
            )
        lines.extend(
            [
                "",
                "说明：`recommended_value` 会按验证集 RMSE 自动选择更优结果；融合优于 WRF 的变量使用融合值，融合劣化的变量保留 WRF 背景场。",
            ]
        )
    if grouped_metrics is not None and not grouped_metrics.empty:
        grouped = grouped_metrics.copy()
        grouped["rmse_reduction_pct"] = pd.to_numeric(grouped.get("rmse_reduction_pct"), errors="coerce")
        grouped = grouped.dropna(subset=["rmse_reduction_pct"]).sort_values("rmse_reduction_pct", ascending=False)
        if not grouped.empty:
            lines.extend(["", "## 地形/植被/风切变分组结论", ""])
            for _, row in grouped.head(6).iterrows():
                lines.append(
                    f"- {row.get('group_feature_zh', row.get('group_feature'))} `{row.get('group_label')}` 组的"
                    f"{_label(str(row.get('target_variable')))} RMSE 改善约 {row['rmse_reduction_pct']:.1f}%。"
                )
    if not comparisons.empty:
        lines.extend(
            [
                "",
                "## 输出文件说明",
                "",
                "- `station_fusion_comparisons.csv`：逐站逐时的观测、WRF、融合值和误差。",
                "- `station_fusion_metrics.csv`：按变量和训练/验证集合汇总的误差指标。",
                "- `figures/`：论文初稿可用的误差对比图、散点图和时序图。",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Paper Figure 1 — Study area overview map
# ---------------------------------------------------------------------------

def plot_study_area_map(
    terrain_grid,
    stations: dict,
    output_path: Path,
    lang: str = "en",
) -> Path:
    """Generate a study-area overview with terrain shaded-relief and station markers.

    ``lang="en"`` (default) matches the English SCI figures; ``"zh"`` keeps Chinese labels.
    Only enabled stations (role train/validation) are drawn; excluded sites are omitted.
    """
    T = {
        "en": {"elev": "Terrain elevation (m)", "train": "training", "val": "validation",
               "lon": "Longitude (°E)", "lat": "Latitude (°N)",
               "title": "Study area and station network, Liupan Mountains"},
        "zh": {"elev": "地形高度 (m)", "train": "训练站", "val": "验证站",
               "lon": "经度 (°E)", "lat": "纬度 (°N)", "title": "六盘山研究区域与站点分布"},
    }[lang]
    lon = np.asarray(terrain_grid["lon"].values, dtype=float)
    lat = np.asarray(terrain_grid["lat"].values, dtype=float)
    terrain_data = np.asarray(terrain_grid["terrain_height"].values, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    terrain_mesh = ax.contourf(lon, lat, terrain_data, levels=20, cmap="terrain", alpha=0.85)
    ax.contour(lon, lat, terrain_data, levels=8, colors="0.3", alpha=0.35, linewidths=0.5)
    cbar = fig.colorbar(terrain_mesh, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(T["elev"])

    for site_id, info in stations.items():
        if info.get("lat") is None or info.get("lon") is None:
            continue
        role = info.get("role")
        if role not in ("train", "validation"):
            continue  # 跳过被排除站(如 53916/Y3207)，不画进研究区图
        is_validation = role == "validation"
        marker = "^" if is_validation else "o"
        color = "#d62728" if is_validation else "#1f77b4"
        size = 60 if is_validation else 45
        label = T["val"] if is_validation else T["train"]
        ax.scatter(
            info["lon"], info["lat"],
            s=size, c=color, marker=marker, edgecolors="white", linewidths=0.8,
            zorder=5, label=label,
        )
        offset_y = 0.008 * (np.nanmax(lat) - np.nanmin(lat))
        ax.annotate(
            site_id, (info["lon"], info["lat"] + offset_y),
            fontsize=6, ha="center", va="bottom",
            color="0.15", fontweight="bold",
        )

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="lower right", fontsize=8)

    ax.set_xlabel(T["lon"])
    ax.set_ylabel(T["lat"])
    ax.set_title(T["title"])
    ax.grid(alpha=0.2, linewidth=0.3)

    # Scale bar (approximate: 10 km)
    x_range = np.nanmax(lon) - np.nanmin(lon)
    scale_bar_deg = 10.0 / 111.0
    x0 = np.nanmin(lon) + 0.05 * x_range
    y0 = np.nanmin(lat) + 0.05 * (np.nanmax(lat) - np.nanmin(lat))
    ax.plot([x0, x0 + scale_bar_deg], [y0, y0], "k-", linewidth=2)
    ax.text(x0 + scale_bar_deg / 2, y0 - 0.003 * (np.nanmax(lat) - np.nanmin(lat)),
            "10 km", ha="center", fontsize=7)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    # 同时输出矢量版：投英文刊要求矢量图，而位图在印刷尺寸下地形阴影会糊。
    # 其余论文图件由 make_paper_figures.py 统一产出 png+pdf，这里补齐研究区图。
    if output_path.suffix.lower() == ".png":
        fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Taylor Diagram
# ---------------------------------------------------------------------------

def plot_taylor_diagram(
    metrics: pd.DataFrame,
    output_path: Path,
) -> Path | None:
    """Taylor diagram comparing WRF and fusion against observations."""
    if metrics.empty:
        return None
    validation = metrics[metrics["split"] == "validation"].copy() if "split" in metrics else metrics.copy()
    if validation.empty:
        return None

    variables = list(validation["target_variable"].dropna().unique())
    if not variables:
        return None

    fig, ax = plt.subplots(figsize=(7, 6.5), dpi=150, subplot_kw={"projection": "polar"})
    ax.scatter(0, 1, marker="*", s=200, c="black", zorder=10, label="观测（参考）")

    colors = plt.cm.Set2(np.linspace(0, 1, len(variables)))
    markers = ["o", "s", "D", "^"]

    for idx, variable in enumerate(variables):
        var_data = validation[validation["target_variable"].eq(variable)]
        if var_data.empty:
            continue

        wrf_r2 = var_data["wrf_r2"].values[0] if "wrf_r2" in var_data else np.nan
        fusion_r2 = var_data["fusion_r2"].values[0] if "fusion_r2" in var_data else np.nan
        wrf_std = var_data.get("wrf_rmse", pd.Series([np.nan])).values[0]
        fusion_std = var_data.get("fusion_rmse", pd.Series([np.nan])).values[0]

        if np.isnan(wrf_r2) or np.isnan(fusion_r2):
            continue

        wrf_corr = np.sqrt(max(0, wrf_r2))
        fusion_corr = np.sqrt(max(0, fusion_r2))
        theta_wrf = np.arccos(min(wrf_corr, 1.0))
        theta_fusion = np.arccos(min(fusion_corr, 1.0))

        color = colors[idx]
        label = _label(variable)
        ax.scatter(theta_wrf, wrf_std, marker=markers[idx % 4], s=80,
                   c=color, edgecolors="0.3", linewidths=0.6, label=f"{label} WRF")
        ax.scatter(theta_fusion, fusion_std, marker=markers[idx % 4], s=80,
                   c=color, edgecolors="0.3", linewidths=0.6, alpha=0.55, label=f"{label} 融合")
        ax.annotate("", xy=(theta_fusion, fusion_std), xytext=(theta_wrf, wrf_std),
                     arrowprops=dict(arrowstyle="->", color=color, lw=1.2, alpha=0.7))

    # Correlation arcs
    angles = np.linspace(0, np.pi / 2, 5)
    for angle in angles:
        ax.plot([angle, angle], [0, ax.get_rmax()], "k-", alpha=0.1, linewidth=0.5)
    for corr_label in [0.0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0]:
        ax.text(np.arccos(corr_label), ax.get_rmax() + ax.get_rmax() * 0.02,
                str(corr_label), ha="center", fontsize=7)

    ax.set_xticklabels([])
    ax.set_ylabel("标准差 / RMSE", fontsize=10)
    ax.set_title("Taylor 图：WRF 与融合结果对比", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.05), fontsize=7, ncol=1)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    # 同时输出矢量版：投英文刊要求矢量图，而位图在印刷尺寸下地形阴影会糊。
    # 其余论文图件由 make_paper_figures.py 统一产出 png+pdf，这里补齐研究区图。
    if output_path.suffix.lower() == ".png":
        fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Spatial Error Maps
# ---------------------------------------------------------------------------

def plot_spatial_error_map(
    comparisons: pd.DataFrame,
    terrain_grid,
    variable: str,
    output_path: Path,
) -> Path | None:
    """IDW-interpolate station errors onto the terrain grid for spatial diagnosis."""
    lon = np.asarray(terrain_grid["lon"].values, dtype=float)
    lat = np.asarray(terrain_grid["lat"].values, dtype=float)
    terrain_data = np.asarray(terrain_grid["terrain_height"].values, dtype=float)

    if comparisons.empty or "target_variable" not in comparisons.columns:
        return None
    data = comparisons[comparisons["target_variable"].eq(variable)].copy()
    if data.empty or "split" not in data:
        return None
    validation = data[data["split"].eq("validation")].copy()
    if validation.empty:
        validation = data.copy()

    validation = validation.dropna(subset=["lat", "lon"])
    validation["error"] = pd.to_numeric(validation["fusion_value"], errors="coerce") - pd.to_numeric(validation["obs_value"], errors="coerce")
    validation = validation.dropna(subset=["error"])
    if len(validation) < 2:
        return None

    station_lats = validation["lat"].values.astype(float)
    station_lons = validation["lon"].values.astype(float)
    station_errors = validation["error"].values.astype(float)

    error_grid = np.zeros_like(lat, dtype=float)
    weight_sum = np.zeros_like(lat, dtype=float)
    for s_lat, s_lon, s_err in zip(station_lats, station_lons, station_errors):
        dlat = (lat - s_lat) * 111.0
        dlon = (lon - s_lon) * 111.0 * np.cos(np.deg2rad(lat))
        dist = np.sqrt(dlat ** 2 + dlon ** 2)
        dist = np.maximum(dist, 0.5)
        weight = 1.0 / dist ** 2
        error_grid += weight * s_err
        weight_sum += weight
    error_grid = np.divide(error_grid, weight_sum, out=np.full_like(error_grid, np.nan), where=weight_sum > 0)

    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=200)
    vmax = max(abs(np.nanmin(error_grid)), abs(np.nanmax(error_grid)), 0.01)
    mesh = ax.contourf(lon, lat, error_grid, levels=14, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.contour(lon, lat, terrain_data, levels=6, colors="k", alpha=0.3, linewidths=0.6)
    ax.scatter(station_lons, station_lats, c=station_errors, cmap="RdBu_r",
               vmin=-vmax, vmax=vmax, s=40, edgecolors="k", linewidths=0.5, zorder=5)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.82)
    cbar.set_label("融合误差")

    ax.set_xlabel("经度 (°E)")
    ax.set_ylabel("纬度 (°N)")
    ax.set_title(f"{_label(variable)} 空间误差分布（融合 - 观测）")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    # 同时输出矢量版：投英文刊要求矢量图，而位图在印刷尺寸下地形阴影会糊。
    # 其余论文图件由 make_paper_figures.py 统一产出 png+pdf，这里补齐研究区图。
    if output_path.suffix.lower() == ".png":
        fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)
    return output_path
