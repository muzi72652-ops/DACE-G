from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Mapping

import pandas as pd

from fusion_project.features import build_station_residual_table
from fusion_project.fusion import ResidualFusionModel
from fusion_project.station_fusion import feature_columns


def _selection_map(model_selection: pd.DataFrame | None) -> dict[str, str]:
    if model_selection is None or model_selection.empty:
        return {}
    if not {"target_variable", "selected_model"}.issubset(model_selection.columns):
        return {}
    return dict(zip(model_selection["target_variable"].astype(str), model_selection["selected_model"].astype(str)))


def _relative_to_root(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def train_final_station_models(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    train_sites: list[str],
    validation_sites: list[str],
    model_selection: pd.DataFrame | None = None,
    station_features: pd.DataFrame | None = None,
) -> tuple[dict[str, dict], pd.DataFrame]:
    selected = _selection_map(model_selection)
    eligible_sites = set(train_sites) | set(validation_sites)
    artifacts: dict[str, dict] = {}
    manifest_rows = []

    for variable in target_variables:
        table = build_station_residual_table(canonical_data, variable, station_features=station_features)
        if table.empty:
            continue
        table = table[table["site_id"].astype(str).isin(eligible_sites)].copy()
        if table.empty:
            continue

        cols = feature_columns(table)
        if not cols:
            cols = ["wrf_value"]
            table["wrf_value"] = pd.to_numeric(table["wrf_value"], errors="coerce")
        model_type = selected.get(variable, "mean")
        model = ResidualFusionModel(variable, model_type=model_type)
        model.fit(table[cols], table["obs_value"], table["wrf_value"], sample_weight=table.get("qc_weight"))
        train_count = int(table["site_id"].astype(str).isin(train_sites).sum())
        validation_count = int(table["site_id"].astype(str).isin(validation_sites).sum())
        metadata = {
            "target_variable": variable,
            "model_type": model_type,
            "feature_columns": cols,
            "training_scope": "train_plus_validation_after_independent_model_selection",
            "sample_count": int(len(table)),
            "train_sample_count": train_count,
            "validation_sample_count": validation_count,
            "site_count": int(table["site_id"].nunique()),
            "train_site_count": len(set(train_sites)),
            "validation_site_count": len(set(validation_sites)),
            "residual_std": float(getattr(model, "residual_std_", 0.0)),
        }
        artifacts[variable] = {"model": model, "metadata": metadata}
        manifest_rows.append(metadata)

    return artifacts, pd.DataFrame(manifest_rows)


def write_model_artifacts(
    artifacts: Mapping[str, dict],
    manifest: pd.DataFrame,
    output_dir: Path | str,
    root: Path | str = ".",
) -> dict:
    output_dir = Path(output_dir)
    root = Path(root)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for variable, artifact in artifacts.items():
        model_path = model_dir / f"station_residual_model_{variable}.pkl"
        metadata_path = model_dir / f"station_residual_model_{variable}.json"
        payload = {
            "model": artifact["model"],
            "metadata": artifact["metadata"],
        }
        with model_path.open("wb") as f:
            pickle.dump(payload, f)
        metadata_path.write_text(json.dumps(artifact["metadata"], ensure_ascii=False, indent=2), encoding="utf-8")
        row = dict(artifact["metadata"])
        row["model_file"] = str(model_path)
        row["metadata_file"] = str(metadata_path)
        row["model_file_relative"] = _relative_to_root(model_path, root)
        row["metadata_file_relative"] = _relative_to_root(metadata_path, root)
        row["feature_columns"] = "|".join(row.get("feature_columns", []))
        rows.append(row)

    manifest_out = pd.DataFrame(rows) if rows else manifest.copy()
    manifest_path = model_dir / "trained_model_manifest.csv"
    manifest_out.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    summary_path = model_dir / "training_summary.md"
    write_training_summary(manifest_out, summary_path)
    return {
        "model_dir": model_dir,
        "manifest": manifest_path,
        "summary": summary_path,
        "model_files": [Path(row["model_file"]) for row in rows],
    }


def write_training_summary(manifest: pd.DataFrame, path: Path | str) -> Path:
    path = Path(path)
    lines = [
        "# 阶段一融合模型训练摘要",
        "",
        "本目录保存站点残差融合模型。模型选择仍以独立验证站点指标为依据，最终模型包在选择完成后使用当前可用配对样本重训，用于后续场融合和新增时段迁移。",
        "",
    ]
    if manifest.empty:
        lines.append("当前没有可保存的模型。")
    else:
        lines.append("| 变量 | 模型 | 样本数 | 特征数 | 残差标准差 |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for _, row in manifest.iterrows():
            features = str(row.get("feature_columns", ""))
            feature_count = 0 if not features else len([name for name in features.split("|") if name])
            lines.append(
                f"| {row.get('target_variable')} | {row.get('model_type')} | "
                f"{int(row.get('sample_count', 0))} | {feature_count} | {float(row.get('residual_std', 0.0)):.3f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_model_config_table(
    trained_models: dict[str, dict],
    manifest: pd.DataFrame,
    output_dir: Path | str,
) -> Path:
    """Generate model_configuration.csv summarising model hyperparameters and metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "model_configuration.csv"

    rows = []
    for variable, artifact in trained_models.items():
        metadata = artifact.get("metadata", {})
        model = artifact.get("model")
        model_type = metadata.get("model_type", "unknown")
        importances = getattr(model, "feature_importances_", None)
        top_features = ""
        if importances:
            top_features = "|".join(
                f"{f}={v:.3f}" for f, v in sorted(importances.items(), key=lambda x: -x[1])[:5]
            )

        rows.append({
            "target_variable": variable,
            "model_type": model_type,
            "n_estimators": 200 if model_type == "random_forest" else "n/a",
            "max_depth": 12 if model_type == "random_forest" else "n/a",
            "random_state": 42 if model_type == "random_forest" else "n/a",
            "feature_count": len(metadata.get("feature_columns", [])),
            "feature_columns": "|".join(metadata.get("feature_columns", [])),
            "top_5_features": top_features,
            "sample_count": metadata.get("sample_count", 0),
            "train_sample_count": metadata.get("train_sample_count", 0),
            "validation_sample_count": metadata.get("validation_sample_count", 0),
            "site_count": metadata.get("site_count", 0),
            "residual_std": metadata.get("residual_std", 0.0),
        })

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_model_artifact(path: Path | str) -> dict:
    path = Path(path)
    with path.open("rb") as f:
        payload = pickle.load(f)
    if not {"model", "metadata"}.issubset(payload):
        raise ValueError(f"Invalid model artifact: {path}")
    return payload


def predict_with_model_artifact(path: Path | str, features: pd.DataFrame, wrf_base) -> pd.DataFrame:
    payload = load_model_artifact(path)
    metadata = payload["metadata"]
    model = payload["model"]
    feature_columns = list(metadata.get("feature_columns", []))
    missing = [column for column in feature_columns if column not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns for {metadata.get('target_variable')}: {missing}")
    return model.predict(features[feature_columns], wrf_base)
