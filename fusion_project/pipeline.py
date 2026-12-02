from __future__ import annotations

from pathlib import Path

import pandas as pd

from fusion_project.config import ProjectConfig, resolve_path
from fusion_project.inventory import InventoryScanner, summarize_inventory
from fusion_project.qc import QualityController


def source_roots(config: ProjectConfig) -> dict[str, Path]:
    roots = {}
    for name, spec in config.sources.items():
        path = spec.get("path")
        if path:
            roots[name] = resolve_path(config.root, path)
    return roots


def source_patterns(config: ProjectConfig) -> dict[str, str]:
    return {
        name: spec.get("file_pattern", "**/*")
        for name, spec in config.sources.items()
        if spec.get("path")
    }


def build_inventory(config: ProjectConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    scanner = InventoryScanner(source_roots(config), source_patterns(config))
    assets = scanner.scan()
    detail = pd.DataFrame([asset.to_dict() for asset in assets])
    summary = summarize_inventory(assets)
    return detail, summary


def qc_summary(df: pd.DataFrame, controller: QualityController | None = None) -> pd.DataFrame:
    controller = controller or QualityController.default()
    checked = controller.apply(df)
    if checked.empty:
        return pd.DataFrame(columns=["source", "variable", "qc_flag", "count"])
    return (
        checked.groupby(["source", "variable", "qc_flag"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["source", "variable", "qc_flag"])
    )


def write_data_completeness_summary(
    canonical_data: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Generate per-source per-variable data completeness summary for the paper."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if canonical_data.empty or not {"source", "variable"}.issubset(canonical_data.columns):
        pd.DataFrame(columns=["source", "variable", "record_count", "site_count",
                              "missing_pct", "qc_error_pct", "start_bjt", "end_bjt"]
                     ).to_csv(output_path, index=False, encoding="utf-8-sig")
        return output_path

    data = canonical_data.copy()
    data["time_bjt"] = pd.to_datetime(data["time_bjt"], errors="coerce")

    summary = (
        data.groupby(["source", "variable"], dropna=False)
        .agg(
            record_count=("value", "size"),
            missing_count=("value", lambda s: s.isna().sum()),
            qc_error_count=("qc_flag", lambda s: s.eq(2).sum()),
            site_count=("site_id", "nunique"),
            start_bjt=("time_bjt", "min"),
            end_bjt=("time_bjt", "max"),
        )
        .reset_index()
    )
    summary["missing_pct"] = (summary["missing_count"] / summary["record_count"] * 100.0).round(1)
    summary["qc_error_pct"] = (summary["qc_error_count"] / summary["record_count"] * 100.0).round(1)
    summary = summary.drop(columns=["missing_count", "qc_error_count"])
    summary.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path
