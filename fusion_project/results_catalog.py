from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


CATALOG_COLUMNS = [
    "artifact_id",
    "category",
    "variable",
    "time_bjt",
    "path",
    "format",
    "description",
    "paper_use",
    "rows",
    "columns",
    "size_bytes",
    "updated_at",
    "age_hours_behind_newest",
    "stale",
]


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _file_format(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    return suffix or "directory"


def _table_shape(path: Path) -> tuple[int | None, int | None]:
    if path.suffix.lower() != ".csv" or not path.exists():
        return None, None
    try:
        frame = pd.read_csv(path, nrows=100000)
    except Exception:
        return None, None
    return int(len(frame)), int(len(frame.columns))


def _artifact_row(
    *,
    artifact_id: str,
    category: str,
    path: Path,
    root: Path,
    variable: str = "",
    time_bjt: str = "",
    description: str = "",
    paper_use: str = "",
) -> dict:
    rows, columns = _table_shape(path)
    stat = path.stat() if path.exists() else None
    return {
        "artifact_id": artifact_id,
        "category": category,
        "variable": variable,
        "time_bjt": time_bjt,
        "path": _relative(path, root),
        "format": _file_format(path),
        "description": description,
        "paper_use": paper_use,
        "rows": rows,
        "columns": columns,
        "size_bytes": int(stat.st_size) if stat else None,
        "updated_at": pd.Timestamp(stat.st_mtime, unit="s").isoformat() if stat else "",
    }


def _variable_from_figure(path: Path) -> str:
    name = path.stem
    for prefix in ["map_", "vertical_", "fig_timeseries_"]:
        if name.startswith(prefix):
            name = name[len(prefix) :]
    for suffix in ["_quad", "_section"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    if "_Y" in name:
        name = name.split("_Y", 1)[0]
    return name


def build_results_catalog(output_dir: Path | str, root: Path | str = ".") -> pd.DataFrame:
    root = Path(root)
    output_dir = Path(output_dir)
    rows: list[dict] = []

    known_tables = {
        "station_fusion_metrics.csv": ("metrics", "", "站点融合训练和验证指标", "论文核心误差表"),
        "station_model_selection.csv": ("metrics", "", "各变量最佳模型选择", "说明模型稳定性和回退策略"),
        "station_fusion_comparisons.csv": ("comparison", "", "逐时逐站观测/WRF/融合对比", "散点图、时间序列和误差诊断"),
        "source_ablation_metrics.csv": ("ablation", "", "多源输入贡献诊断", "消融实验表"),
        "stability_validation_metrics.csv": ("stability", "", "站点留一和时间分块稳定性验证", "模型泛化能力证据"),
        "grouped_validation_metrics.csv": ("mechanism", "", "地形、植被、低空风切变分组验证", "机制分析表"),
        "device_coverage.csv": ("inventory", "", "辅助观测设备覆盖情况", "数据来源说明"),
        "inventory_summary.csv": ("inventory", "", "原始数据源清单汇总", "数据可追溯性"),
        "inventory_detail.csv": ("inventory", "", "原始文件级清单", "原始数据审计"),
        "terrain_vegetation_station_features.csv": ("feature", "", "站点地形和植被特征", "机制解释变量"),
        "boundary_layer_features_station.csv": ("feature", "", "站点边界层和风切变特征", "低空风切变机制解释变量"),
        "feature_importance.csv": ("feature", "", "特征重要性（Gini/SHAP）", "机制分析和模型可解释性"),
        "model_configuration.csv": ("metrics", "", "模型超参数和配置一览", "论文方法部分"),
        "data_completeness.csv": ("inventory", "", "各数据源变量完整性和缺失率", "数据来源说明"),
        # 论文主结论所在的表。此前全部不在索引里——`results_catalog.csv` 只收录了
        # 固定划分那一套偏乐观的指标，而真正该引用的嵌套交叉验证和垂直验证结果
        # 一条都查不到。
        "nested_loso_summary.csv": ("cross_validation", "", "留一站嵌套交叉验证汇总（含分块 bootstrap 区间）", "论文主结论表"),
        "nested_loso_per_station.csv": ("cross_validation", "", "嵌套交叉验证逐站留出结果", "站间一致性证据"),
        "model_selection_optimism.csv": ("cross_validation", "", "在评分折挑模型造成的虚高", "方法学论证"),
        "vertical_validation_metrics.csv": ("vertical", "", "0-3 km 逐层模式误差（含有效样本量）", "垂直误差结构，论文核心图"),
        "vertical_profile_coverage.csv": ("vertical", "", "0-3 km 廓线观测逐层覆盖", "数据可用性说明"),
        "vertical_increment_profile.csv": ("vertical", "", "观测拟合的垂直增量系数与技巧门控结果", "垂直分配方案"),
        "vertical_increment_holdout.csv": ("vertical", "", "垂直增量方案样本外检验（含不订正基准）", "论证 exp(-z/1500) 有害"),
        "profile_data_survey.csv": ("vertical", "", "廓线设备数据总量勘查", "数据来源说明"),
    }
    for name, (category, variable, description, paper_use) in known_tables.items():
        path = output_dir / name
        if path.exists():
            rows.append(
                _artifact_row(
                    artifact_id=path.stem,
                    category=category,
                    variable=variable,
                    path=path,
                    root=root,
                    description=description,
                    paper_use=paper_use,
                )
            )

    for path, description, paper_use in [
        (output_dir / "terrain_vegetation_grid.nc", "网格地形和植被特征", "空间机制背景场"),
        (output_dir / "boundary_layer_features_grid.nc", "网格边界层和低空风切变特征", "低空风切变空间机制"),
    ]:
        if path.exists():
            rows.append(
                _artifact_row(
                    artifact_id=path.stem,
                    category="field",
                    path=path,
                    root=root,
                    description=description,
                    paper_use=paper_use,
                )
            )

    field_index = output_dir / "fields" / "surface_field_index.csv"
    if field_index.exists():
        rows.append(
            _artifact_row(
                artifact_id="surface_field_index",
                category="field",
                path=field_index,
                root=root,
                description="高分辨率气象场索引",
                paper_use="定位典型时次 2D 和 0-3 km 场",
            )
        )
        try:
            index = pd.read_csv(field_index)
        except Exception:
            index = pd.DataFrame()
        for _, item in index.iterrows():
            time_bjt = str(item.get("time_bjt", ""))
            for column, description in [
                ("surface_file", "近地面 2D 高分辨率融合场"),
                ("volume_file", "0-3 km 低层三维诊断融合场"),
            ]:
                value = item.get(column, "")
                if pd.isna(value) or not str(value).strip():
                    continue
                field_path = Path(str(value))
                if not field_path.is_absolute():
                    field_path = root / field_path
                if field_path.exists():
                    rows.append(
                        _artifact_row(
                            artifact_id=field_path.stem,
                            category="field",
                            path=field_path,
                            root=root,
                            time_bjt=time_bjt,
                            description=description,
                            paper_use="论文典型个例空间分布和垂直剖面",
                        )
                    )

    model_manifest = output_dir / "models" / "trained_model_manifest.csv"
    if model_manifest.exists():
        rows.append(
            _artifact_row(
                artifact_id="trained_model_manifest",
                category="model",
                path=model_manifest,
                root=root,
                description="最终可复用融合模型清单",
                paper_use="模型复现和迁移说明",
            )
        )
        try:
            manifest = pd.read_csv(model_manifest)
        except Exception:
            manifest = pd.DataFrame()
        for _, item in manifest.iterrows():
            variable = str(item.get("target_variable", ""))
            for column, label in [("model_file", "模型 pickle"), ("metadata_file", "模型元数据")]:
                value = item.get(column, "")
                if pd.isna(value) or not str(value).strip():
                    continue
                model_path = Path(str(value))
                if not model_path.is_absolute():
                    model_path = root / model_path
                if model_path.exists():
                    rows.append(
                        _artifact_row(
                            artifact_id=model_path.stem,
                            category="model",
                            variable=variable,
                            path=model_path,
                            root=root,
                            description=f"{variable} {label}",
                            paper_use="模型复用和方法可追溯",
                        )
                    )

    figures_dir = output_dir / "figures"
    if figures_dir.exists():
        for path in sorted(figures_dir.rglob("*.png")):
            variable = _variable_from_figure(path)
            rows.append(
                _artifact_row(
                    artifact_id=path.stem,
                    category="figure",
                    variable=variable,
                    path=path,
                    root=root,
                    description="论文候选图件",
                    paper_use="结果展示",
                )
            )

    catalog = pd.DataFrame(rows, columns=CATALOG_COLUMNS)
    catalog = flag_stale_artifacts(catalog)
    return catalog.sort_values(["category", "variable", "artifact_id"], na_position="last").reset_index(drop=True)


# Products left over from an earlier run stay on disk and get catalogued as if they were
# current. That is how figures for a station with fabricated coordinates, and a field for
# a time step outside the configured window, ended up indexed as paper products.
STALE_AGE_HOURS = 6.0


def flag_stale_artifacts(catalog: pd.DataFrame, max_age_hours: float = STALE_AGE_HOURS) -> pd.DataFrame:
    """Mark artifacts far older than the newest one as leftovers from a previous run."""
    flagged = catalog.copy()
    if flagged.empty or "updated_at" not in flagged.columns:
        flagged["stale"] = pd.Series(dtype=bool)
        flagged["age_hours_behind_newest"] = pd.Series(dtype=float)
        return flagged
    updated = pd.to_datetime(flagged["updated_at"], errors="coerce")
    newest = updated.max()
    behind = (newest - updated).dt.total_seconds() / 3600.0
    flagged["age_hours_behind_newest"] = behind.round(2)
    flagged["stale"] = behind > float(max_age_hours)
    return flagged


def write_results_catalog(output_dir: Path | str, root: Path | str = ".") -> dict:
    output_dir = Path(output_dir)
    catalog = build_results_catalog(output_dir, root=root)
    csv_path = output_dir / "results_catalog.csv"
    json_path = output_dir / "results_catalog.json"
    catalog.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(json.dumps(catalog.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")
    return {"catalog": catalog, "csv": csv_path, "json": json_path}


def query_results_catalog(
    catalog_path: Path | str,
    *,
    kind: str | None = None,
    variable: str | None = None,
) -> pd.DataFrame:
    catalog_path = Path(catalog_path)
    catalog = pd.read_csv(catalog_path, encoding="utf-8-sig")
    if kind:
        catalog = catalog[catalog["category"].astype(str).eq(kind)]
    if variable:
        variable_text = str(variable)
        catalog = catalog[
            catalog["variable"].fillna("").astype(str).eq(variable_text)
            | catalog["artifact_id"].fillna("").astype(str).str.contains(variable_text, case=False, regex=False)
            | catalog["path"].fillna("").astype(str).str.contains(variable_text, case=False, regex=False)
        ]
    return catalog.reset_index(drop=True)
