from __future__ import annotations

from pathlib import Path

import pandas as pd

from fusion_project.boundary_layer_features import generate_boundary_layer_station_features, write_boundary_layer_products
from fusion_project.config import load_project_config, resolve_path
from fusion_project.device_loaders import FluxTowerLoader, MicrowaveRadiometerLoader, SonicAnemometerLoader
from fusion_project.gating import GatingConfig, risk_based_gate
from fusion_project.feature_importance import write_feature_importance
from fusion_project.field_generation import write_field_output_collection
from fusion_project.loaders import DisasterObsLoader, WRFPointLoader, WindProfilerLoader
from fusion_project.model_artifacts import train_final_station_models, write_model_artifacts, write_model_config_table
from fusion_project.pipeline import build_inventory, write_data_completeness_summary
from fusion_project.qc import QualityController
from fusion_project.reporting import (
    add_recommended_estimate,
    create_field_figures,
    create_paper_outputs,
    plot_spatial_error_map,
    plot_study_area_map,
    plot_taylor_diagram,
    write_grouped_validation_metrics,
    write_project_audit,
)
from fusion_project.results_catalog import write_results_catalog
from fusion_project.cross_validation import (
    block_length_sensitivity_table,
    build_cv_ablation,
    nested_loso_predictions,
    optimism_of_naive_selection,
    per_station_nested_metrics,
    phase_subset_metrics,
    summarise_nested_loso,
)
from fusion_project.stability_validation import build_stability_validation_metrics, write_stability_validation_metrics
from fusion_project.station_fusion import (
    build_feature_contract_frame,
    run_station_model_suite,
    run_station_residual_fusion,
    split_site_lists,
)
from fusion_project.terrain_vegetation import generate_terrain_vegetation_station_features, write_terrain_vegetation_products
from fusion_project.vertical_profiles import collect_wrf_profiles, write_vertical_validation_products


def next_available_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"No available output path near {path}")


def write_csv_with_fallback(df: pd.DataFrame, path: Path) -> Path:
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    except PermissionError:
        fallback = next_available_path(path)
        df.to_csv(fallback, index=False, encoding="utf-8-sig")
        return fallback


def write_device_coverage(device_data: pd.DataFrame, output_dir: Path | str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "device_coverage.csv"
    required = {"source", "variable", "time_bjt", "site_id"}
    if device_data.empty or not required.issubset(device_data.columns):
        coverage = pd.DataFrame(columns=["source", "variable", "record_count", "site_count", "start_bjt", "end_bjt"])
    else:
        data = device_data.copy()
        data["time_bjt"] = pd.to_datetime(data["time_bjt"], errors="coerce")
        coverage = (
            data.groupby(["source", "variable"], dropna=False)
            .agg(
                record_count=("site_id", "size"),
                site_count=("site_id", "nunique"),
                start_bjt=("time_bjt", "min"),
                end_bjt=("time_bjt", "max"),
            )
            .reset_index()
        )
    return write_csv_with_fallback(coverage, path)


def write_feature_contract(
    canonical_data: pd.DataFrame,
    target_variables: list[str],
    output_dir: Path | str,
    *,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
) -> Path:
    """Export the per-run deployment-contract manifest (W1/C1) to ``feature_contract.csv``.

    One row per candidate predictor column: source category, availability under each
    deployment target τ (new_grid / new_station / new_time), whether it is selected for
    the paper's τ, and the reason. Lets the reviewer see exactly which columns are and
    are not deployment-available, and why.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = build_feature_contract_frame(
        canonical_data,
        target_variables,
        station_features=station_features,
        snap_minutes=snap_minutes,
    )
    return write_csv_with_fallback(frame, output_dir / "feature_contract.csv")


def write_source_ablation_metrics(metrics: pd.DataFrame, output_dir: Path | str, loaded_sources: list[str] | None = None) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = metrics[metrics["split"].eq("validation")].copy() if not metrics.empty and "split" in metrics else metrics.copy()
    rows = []
    for _, row in validation.iterrows():
        rows.append(
            {
                "experiment": "WRF only",
                "target_variable": row.get("target_variable"),
                "rmse": row.get("wrf_rmse"),
                "mae": row.get("wrf_mae"),
                "status": "evaluated",
            }
        )
        rows.append(
            {
                "experiment": "WRF + 自动站残差",
                "target_variable": row.get("target_variable"),
                "rmse": row.get("fusion_rmse"),
                "mae": row.get("fusion_mae"),
                "status": "evaluated",
            }
        )
        for source in loaded_sources or []:
            rows.append(
                {
                    "experiment": f"WRF + 自动站 + {source}",
                    "target_variable": row.get("target_variable"),
                    "rmse": row.get("fusion_rmse"),
                    "mae": row.get("fusion_mae"),
                    "status": "loaded_for_feature_pool",
                }
            )
    path = output_dir / "source_ablation_metrics.csv"
    return write_csv_with_fallback(pd.DataFrame(rows), path)


def build_source_ablation_metrics(
    canonical_data: pd.DataFrame,
    target_variables: list[str],
    train_sites: list[str],
    validation_sites: list[str],
    auxiliary_sources: list[str] | None = None,
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required = {"target_variable", "split", "wrf_rmse", "fusion_rmse", "wrf_mae", "fusion_mae"}
    if canonical_data.empty or "source" not in canonical_data:
        return pd.DataFrame(
            columns=[
                "experiment",
                "included_sources",
                "target_variable",
                "selected_model",
                "sample_count",
                "wrf_rmse",
                "fusion_rmse",
                "wrf_mae",
                "fusion_mae",
                "wrf_bias",
                "fusion_bias",
                "wrf_r2",
                "fusion_r2",
                "status",
            ]
        )

    base_sources = {"obs_disaster", "wrf_les"}
    available_sources = sorted(
        source
        for source in set(auxiliary_sources or [])
        if source in set(canonical_data["source"].dropna().astype(str))
    )
    experiments = [("WRF + 自动站残差", [])] + [(f"WRF + 自动站 + {source}", [source]) for source in available_sources]
    rows = []
    wrf_rows_written: set[str] = set()

    for experiment_name, included_sources in experiments:
        selected_sources = base_sources | set(included_sources)
        subset = canonical_data[canonical_data["source"].astype(str).isin(selected_sources)].copy()
        comparisons, metrics, selection = run_station_model_suite(
            subset,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
            model_types=model_types,
            station_features=station_features,
        )
        if metrics.empty or not required.issubset(metrics.columns):
            continue
        validation = metrics[metrics["split"].eq("validation")].copy()
        if validation.empty:
            validation = metrics.copy()
        selected_models = {}
        if not selection.empty and {"target_variable", "selected_model"}.issubset(selection.columns):
            selected_models = dict(zip(selection["target_variable"], selection["selected_model"]))

        for _, row in validation.iterrows():
            variable = row.get("target_variable")
            if variable not in wrf_rows_written:
                rows.append(
                    {
                        "experiment": "WRF only",
                        "included_sources": "",
                        "target_variable": variable,
                        "selected_model": "none",
                        "sample_count": row.get("sample_count"),
                        "wrf_rmse": row.get("wrf_rmse"),
                        "fusion_rmse": row.get("wrf_rmse"),
                        "wrf_mae": row.get("wrf_mae"),
                        "fusion_mae": row.get("wrf_mae"),
                        "wrf_bias": row.get("wrf_bias"),
                        "fusion_bias": row.get("wrf_bias"),
                        "wrf_r2": row.get("wrf_r2"),
                        "fusion_r2": row.get("wrf_r2"),
                        "status": "evaluated",
                    }
                )
                wrf_rows_written.add(variable)
            rows.append(
                {
                    "experiment": experiment_name,
                    "included_sources": "+".join(included_sources),
                    "target_variable": variable,
                    "selected_model": selected_models.get(variable, row.get("model_type")),
                    "sample_count": row.get("sample_count"),
                    "wrf_rmse": row.get("wrf_rmse"),
                    "fusion_rmse": row.get("fusion_rmse"),
                    "wrf_mae": row.get("wrf_mae"),
                    "fusion_mae": row.get("fusion_mae"),
                    "wrf_bias": row.get("wrf_bias"),
                    "fusion_bias": row.get("fusion_bias"),
                    "wrf_r2": row.get("wrf_r2"),
                    "fusion_r2": row.get("fusion_r2"),
                    "status": "evaluated",
                }
            )

    return pd.DataFrame(rows)


def _filter_time_range(data: pd.DataFrame, config) -> pd.DataFrame:
    if data.empty:
        return data
    time_range = config.time_range
    filtered = data.copy()
    if time_range.get("start_bjt"):
        filtered = filtered[filtered["time_bjt"] >= pd.Timestamp(time_range["start_bjt"])]
    if time_range.get("end_bjt"):
        filtered = filtered[filtered["time_bjt"] <= pd.Timestamp(time_range["end_bjt"])]
    return filtered


def load_device_data(config) -> pd.DataFrame:
    devices = config.experiment.get("devices", {})
    if devices.get("enabled", True) is False:
        return pd.DataFrame()
    max_files = devices.get("max_files_per_source", 3)
    loader_specs = [
        (WindProfilerLoader(config), devices.get("wind_profiler_max_files", None)),
        (SonicAnemometerLoader(config), devices.get("sonic_max_files", max_files)),
        (FluxTowerLoader(config), devices.get("flux_max_files", max_files)),
    ]
    if devices.get("microwave_enabled", False):
        loader_specs.insert(1, (MicrowaveRadiometerLoader(config), devices.get("microwave_max_files", max_files)))
    frames = []
    for loader, loader_max_files in loader_specs:
        try:
            frame = loader.load(max_files=loader_max_files)
        except Exception:
            frame = pd.DataFrame()
        if not frame.empty:
            frames.append(_filter_time_range(frame, config))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def select_representative_files(files: list[Path], max_count: int | None) -> list[Path]:
    if not files:
        return []
    if max_count is None:
        return files
    max_count = max(0, int(max_count))
    if max_count == 0:
        return []
    if len(files) <= max_count:
        return files
    if max_count == 1:
        return [files[0]]
    step = (len(files) - 1) / (max_count - 1)
    indices = sorted({round(i * step) for i in range(max_count)})
    return [files[index] for index in indices]


def write_field_products(
    config,
    comparisons: pd.DataFrame,
    output_dir: Path | str,
    variables: list[str],
    increment_profile: pd.DataFrame | None = None,
) -> dict:
    field_config = config.experiment.get("field", {})
    if field_config.get("enabled", False) is False:
        return {}
    try:
        import xarray as xr
    except Exception:
        return {}

    source = config.sources.get("wrf_les", {})
    root = resolve_path(config.root, source.get("path", ""))
    files = sorted(root.glob(source.get("file_pattern", "wrfout_d05_*")))
    if not files:
        return {}
    spatial = field_config.get("spatial_adjustment", {})
    radius = spatial.get("radius_km", 30.0)
    matching_window = spatial.get("matching_window_minutes", 31.0)
    agl_levels = field_config.get("agl_levels_m", [0, 100, 250, 500, 1000, 1500, 2000, 3000])
    selected_files = select_representative_files(files, field_config.get("max_output_times", 1))
    if not selected_files:
        return {}
    fields_dir = Path(output_dir) / "fields"
    datasets = []
    for file in selected_files:
        with xr.open_dataset(file) as ds:
            datasets.append(ds.isel(Time=slice(0, 1)).load() if "Time" in ds.dims else ds.load())
    outputs = write_field_output_collection(
        datasets,
        comparisons,
        output_dir=fields_dir,
        variables=variables,
        agl_levels_m=agl_levels,
        radius_km=radius,
        matching_window_minutes=matching_window,
        wrf_timezone=source.get("timezone", "UTC"),
        increment_profile=increment_profile,
    )
    if outputs.get("surface") is None or outputs.get("volume") is None:
        return outputs
    outputs["field_figures"] = create_field_figures(
        outputs["surface"],
        outputs["volume"],
        Path(output_dir) / "figures",
        variables=variables,
        stations=config.stations,
    )
    return outputs


def load_wrf_land_surface_dataset(config):
    try:
        import xarray as xr
    except Exception:
        return None

    source = config.sources.get("wrf_les", {})
    root = resolve_path(config.root, source.get("path", ""))
    files = sorted(root.glob(source.get("file_pattern", "wrfout_d05_*")))
    if not files:
        return None
    wanted = ["XLAT", "XLONG", "HGT", "VEGFRA", "LU_INDEX", "LAI_VEGMASK"]
    with xr.open_dataset(files[0]) as ds:
        variables = {}
        for name in wanted:
            if name not in ds:
                continue
            data = ds[name]
            if "Time" in data.dims:
                data = data.isel(Time=slice(0, 1))
            variables[name] = data.load()
        if not variables:
            return None
        return xr.Dataset(variables)


def load_wrf_boundary_layer_dataset(config):
    try:
        import xarray as xr
    except Exception:
        return None

    source = config.sources.get("wrf_les", {})
    root = resolve_path(config.root, source.get("path", ""))
    files = sorted(root.glob(source.get("file_pattern", "wrfout_d05_*")))
    if not files:
        return None
    wanted = ["XLAT", "XLONG", "HGT", "U", "V", "W", "PH", "PHB", "PBLH", "HFX", "LH", "UST", "QFX"]
    max_times = config.experiment.get("boundary_layer", {}).get(
        "max_output_times", config.experiment.get("field", {}).get("max_output_times", 1)
    )
    selected_files = select_representative_files(files, max_times)
    datasets = []
    for file in selected_files:
        with xr.open_dataset(file) as ds:
            variables = {}
            for name in wanted:
                if name in ds:
                    data = ds[name]
                    if "Time" in data.dims:
                        data = data.isel(Time=slice(0, 1))
                    variables[name] = data.load()
            if variables:
                datasets.append(xr.Dataset(variables))
    if not datasets:
        return None
    if len(datasets) == 1:
        return datasets[0]
    return xr.concat(datasets, dim="Time")


def build_station_feature_frame(config, wrf_land_surface=None, wrf_boundary_layer=None) -> pd.DataFrame:
    frames = []
    if wrf_land_surface is not None:
        frames.append(generate_terrain_vegetation_station_features(wrf_land_surface, config.stations))
    if wrf_boundary_layer is not None:
        frames.append(generate_boundary_layer_station_features(wrf_boundary_layer, config.stations))
    if not frames:
        return pd.DataFrame()

    merged = None
    for frame in frames:
        if frame.empty or "site_id" not in frame:
            continue
        numeric_columns = [column for column in frame.columns if column == "site_id" or pd.api.types.is_numeric_dtype(frame[column])]
        compact = frame[numeric_columns].drop_duplicates(subset=["site_id"])
        merged = compact if merged is None else merged.merge(compact, on="site_id", how="outer", suffixes=("", "_boundary"))
    return merged if merged is not None else pd.DataFrame()


def write_station_fusion_outputs(
    comparisons: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path | str,
    model_selection: pd.DataFrame | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    enriched = add_recommended_estimate(comparisons, metrics)
    comparison_path = write_csv_with_fallback(enriched, output_dir / "station_fusion_comparisons.csv")
    metrics_path = write_csv_with_fallback(metrics, output_dir / "station_fusion_metrics.csv")
    grouped_metrics_path = write_grouped_validation_metrics(enriched, output_dir)
    grouped_metrics = pd.read_csv(grouped_metrics_path, encoding="utf-8-sig") if grouped_metrics_path.exists() else pd.DataFrame()
    selection_path = None
    if model_selection is not None and not model_selection.empty:
        selection_path = write_csv_with_fallback(model_selection, output_dir / "station_model_selection.csv")
    paper_outputs = create_paper_outputs(enriched, metrics, output_dir, grouped_metrics=grouped_metrics)
    audit_path = write_project_audit(metrics, model_selection if model_selection is not None else pd.DataFrame(), output_dir / "项目不足与后续优化.md")
    return {
        "comparisons": comparison_path,
        "metrics": metrics_path,
        "model_selection": selection_path,
        "grouped_validation_metrics": grouped_metrics_path,
        "audit": audit_path,
        "summary": paper_outputs["summary"],
        "figures": paper_outputs["figures"],
    }


def collect_wrf_profiles_cached(
    wrf_files: list[Path],
    profile_sites: dict,
    *,
    levels_m: list[float] | None,
    wrf_timezone: str,
    cache_dir: Path,
    enabled: bool = True,
) -> pd.DataFrame:
    """``collect_wrf_profiles``, memoised on disk.

    Extracting site columns from every ``wrfout`` file is by far the slowest step in the
    run -- 480 files off an external disk, each needing PH/PHB, T, QVAPOR and the
    destaggered winds, about two hours. The result depends only on the file list, the
    requested sites and the target levels, none of which change when the fusion code
    does, so a rerun to pick up a gate threshold or a new metric should not pay for it
    again. The key covers all three inputs plus each file's size and mtime, so a
    re-copied or re-run simulation invalidates the cache rather than being served stale.
    """
    if not enabled:
        return collect_wrf_profiles(wrf_files, profile_sites, levels_m=levels_m, wrf_timezone=wrf_timezone)

    import hashlib
    import json

    try:
        signature = json.dumps(
            {
                "files": [[str(f), f.stat().st_size, int(f.stat().st_mtime)] for f in wrf_files],
                "sites": sorted(profile_sites),
                "levels": list(levels_m) if levels_m is not None else None,
                "timezone": wrf_timezone,
            },
            sort_keys=True,
        )
    except OSError:
        return collect_wrf_profiles(wrf_files, profile_sites, levels_m=levels_m, wrf_timezone=wrf_timezone)

    cache_dir = Path(cache_dir)
    cache_path = cache_dir / f"wrf_profiles_{hashlib.sha1(signature.encode()).hexdigest()[:16]}.csv"
    if cache_path.exists():
        cached = pd.read_csv(cache_path, encoding="utf-8-sig")
        if "time_bjt" in cached.columns:
            cached["time_bjt"] = pd.to_datetime(cached["time_bjt"], errors="coerce")
        return cached

    profiles = collect_wrf_profiles(wrf_files, profile_sites, levels_m=levels_m, wrf_timezone=wrf_timezone)
    if not profiles.empty:
        cache_dir.mkdir(parents=True, exist_ok=True)
        profiles.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return profiles


def write_nested_cv_products(
    checked: pd.DataFrame,
    output_dir: Path | str,
    *,
    target_variables: list[str],
    sites: list[str],
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
    config=None,
) -> dict:
    """Nested leave-one-station-out cross-validation, with bootstrap intervals.

    This is the paper's primary surface result and belongs in the main run. Everything
    beside it -- ``station_fusion_metrics.csv``, the stability table -- picks the best of
    several candidate models on the same stations it then scores, so its numbers are
    optimistic by construction (measured here as ``model_selection_optimism.csv``: 39%
    on pressure, 20% on wind). While this only ran from ``tools/run_nested_cv.py``, a
    plain ``main.py`` refreshed the optimistic tables and left the honest ones untouched
    and dated, so the two disagreed and nothing in the run said which was current.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv_config = (config.experiment.get("cross_validation", {}) if config is not None else {}) or {}
    if not cv_config.get("enabled", True) or checked.empty or len(sites) < 3:
        return {}

    predictions = nested_loso_predictions(
        checked,
        target_variables=target_variables,
        sites=sites,
        model_types=cv_config.get("model_types"),
        station_features=station_features,
        snap_minutes=snap_minutes,
    )
    if predictions.empty:
        return {}

    n_boot = int(cv_config.get("n_boot", 1000))
    outputs = {
        "predictions": write_csv_with_fallback(
            predictions, output_dir / "nested_loso_predictions.csv"
        ),
        "summary": write_csv_with_fallback(
            summarise_nested_loso(predictions, n_boot=n_boot), output_dir / "nested_loso_summary.csv"
        ),
        "per_station": write_csv_with_fallback(
            per_station_nested_metrics(
                predictions,
                expected_sites={v: sorted(str(s) for s in sites) for v in target_variables},
            ),
            output_dir / "nested_loso_per_station.csv",
        ),
        "prediction_count": int(len(predictions)),
    }
    if cv_config.get("measure_selection_optimism", True):
        outputs["optimism"] = write_csv_with_fallback(
            optimism_of_naive_selection(
                checked,
                target_variables=target_variables,
                sites=sites,
                model_types=cv_config.get("model_types"),
                station_features=station_features,
                snap_minutes=snap_minutes,
            ),
            output_dir / "model_selection_optimism.csv",
        )
    # Ablation: leave-one-station-out vs random k-fold on the same data. The gap is the
    # skill a spatially-leaky evaluation would have over-reported.
    outputs["cv_ablation"] = write_csv_with_fallback(
        build_cv_ablation(
            checked,
            target_variables=target_variables,
            sites=sites,
            model_types=cv_config.get("model_types"),
            station_features=station_features,
            snap_minutes=snap_minutes,
        ),
        output_dir / "cv_ablation.csv",
    )
    # Real-case robustness (W5/C5): per-station paired diff (above), block-length sensitivity
    # and frozen day/night phase subsets. Phase defs / min samples / block lengths are frozen
    # in config (P2 anti post-hoc); phase subsets are descriptive only.
    robustness_config = (config.experiment.get("robustness", {}) if config is not None else {}) or {}
    if robustness_config.get("enabled", True):
        outputs["block_sensitivity"] = write_csv_with_fallback(
            block_length_sensitivity_table(
                predictions,
                block_sizes=robustness_config.get("block_sizes"),
                n_boot=int(robustness_config.get("n_boot", 500)),
            ),
            output_dir / "nested_loso_block_sensitivity.csv",
        )
        outputs["phase_subsets"] = write_csv_with_fallback(
            phase_subset_metrics(
                predictions,
                phases=robustness_config.get("phases", []),
                min_samples=int(robustness_config.get("min_phase_samples", 50)),
            ),
            output_dir / "nested_loso_phase_subsets.csv",
        )
    # Risk-aware screening: the pooled, null-centred bootstrap evidence is adjusted across
    # variables, then combined with a one-sided per-station non-inferiority safeguard.  The
    # saved out-of-sample predictions above make every station bound independently auditable.
    gating_config = (config.experiment.get("gating", {}) if config is not None else {}) or {}
    if gating_config.get("enabled", True):
        decisions = risk_based_gate(
            predictions,
            config=GatingConfig(
                delta=gating_config.get("delta", 0.0),
                alpha=gating_config.get("alpha", 0.05),
                method=gating_config.get("method", "BY"),
                n_boot=int(gating_config.get("n_boot", n_boot)),
                block_size=gating_config.get("block_size"),
                random_state=int(gating_config.get("random_state", 42)),
                station_margin_fraction=float(gating_config.get("station_margin_fraction", 0.0)),
                station_confidence=float(gating_config.get("station_confidence", 0.95)),
                require_station_noninferiority=bool(
                    gating_config.get("require_station_noninferiority", True)
                ),
            ),
        )
        outputs["gating"] = write_csv_with_fallback(decisions, output_dir / "gating_decisions.csv")
    return outputs


def run_full_project(
    root: Path | str = ".",
    experiment: Path | str = "configs/liupan_les256_48h.yaml",
    output: Path | str = "outputs/paper",
    model: str | None = None,
) -> dict:
    root = Path(root)
    output_dir = Path(output)
    config = load_project_config(experiment, root=root)
    output_dir.mkdir(parents=True, exist_ok=True)

    detail, summary = build_inventory(config)
    inventory_detail = write_csv_with_fallback(detail, output_dir / "inventory_detail.csv")
    inventory_summary = write_csv_with_fallback(summary, output_dir / "inventory_summary.csv")

    train_sites, validation_sites = split_site_lists(config.stations)
    station_ids = sorted(set(train_sites + validation_sites))
    obs = DisasterObsLoader(config).load(station_ids=station_ids)
    wrf = WRFPointLoader(config).load(station_ids=station_ids)
    obs = _filter_time_range(obs, config)
    wrf = _filter_time_range(wrf, config)
    device_data = load_device_data(config)
    device_coverage = write_device_coverage(device_data, output_dir)
    data = pd.concat([obs, wrf, device_data], ignore_index=True)
    controller = QualityController.from_variable_registry(config.variables)
    checked = controller.apply(data)
    wrf_land_surface = load_wrf_land_surface_dataset(config)
    wrf_boundary_layer = load_wrf_boundary_layer_dataset(config)
    station_features = build_station_feature_frame(config, wrf_land_surface, wrf_boundary_layer)

    fusion_config = config.experiment.get("fusion", {})
    target_variables = fusion_config.get("target_variables", [])
    model_type = model or fusion_config.get("default_model", "auto")
    # Align observation and model clocks before pairing: the sources run at 1, 5 and
    # 6 minute intervals, so an exact-time join drops most automatic-station records.
    snap_minutes = fusion_config.get(
        "snap_minutes", config.sources.get("wrf_les", {}).get("output_interval_minutes")
    )
    feature_contract_path = write_feature_contract(
        checked,
        target_variables,
        output_dir,
        station_features=station_features,
        snap_minutes=snap_minutes,
    )
    if model_type == "auto":
        comparisons, metrics, selection = run_station_model_suite(
            checked,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
            station_features=station_features,
            snap_minutes=snap_minutes,
            variable_model_overrides=fusion_config.get("model_overrides"),
        )
    else:
        comparisons, metrics = run_station_residual_fusion(
            checked,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
            model_type=model_type,
            station_features=station_features,
            snap_minutes=snap_minutes,
        )
        selection = pd.DataFrame()

    fusion_outputs = write_station_fusion_outputs(comparisons, metrics, output_dir, selection)
    trained_models, model_manifest = train_final_station_models(
        checked,
        target_variables=target_variables,
        train_sites=train_sites,
        validation_sites=validation_sites,
        model_selection=selection,
        station_features=station_features,
    )
    model_artifacts = write_model_artifacts(trained_models, model_manifest, output_dir, root=root)
    feature_importance_outputs = write_feature_importance(trained_models, output_dir)
    model_config_path = write_model_config_table(trained_models, model_manifest, output_dir)
    data_completeness_path = write_data_completeness_summary(checked, output_dir / "data_completeness.csv")
    loaded_sources = sorted(device_data["source"].dropna().unique().tolist()) if not device_data.empty and "source" in device_data else []
    ablation_config = config.experiment.get("ablation", {})
    if ablation_config.get("enabled", True):
        ablation_metrics = build_source_ablation_metrics(
            checked,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
            auxiliary_sources=loaded_sources,
            model_types=ablation_config.get("model_types"),
            station_features=station_features,
        )
    else:
        ablation_metrics = pd.DataFrame()
    source_ablation = write_csv_with_fallback(ablation_metrics, output_dir / "source_ablation_metrics.csv")
    stability_config = config.experiment.get("stability", {})
    if stability_config.get("enabled", True):
        stability_metrics = build_stability_validation_metrics(
            checked,
            target_variables=target_variables,
            candidate_sites=station_ids,
            model_types=stability_config.get("model_types"),
            station_features=station_features,
            time_blocks=stability_config.get("time_blocks", 3),
            max_leave_one_sites=stability_config.get("max_leave_one_sites"),
        )
    else:
        stability_metrics = pd.DataFrame()
    stability_validation = write_stability_validation_metrics(stability_metrics, output_dir)
    nested_cv = write_nested_cv_products(
        checked,
        output_dir,
        target_variables=target_variables,
        sites=station_ids,
        station_features=station_features,
        snap_minutes=snap_minutes,
        config=config,
    )
    terrain_vegetation = (
        write_terrain_vegetation_products(wrf_land_surface, config.stations, output_dir) if wrf_land_surface is not None else {}
    )
    boundary_layer = (
        write_boundary_layer_products(wrf_boundary_layer, config.stations, output_dir) if wrf_boundary_layer is not None else {}
    )

    # New paper figures
    paper_figures = {}
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    if wrf_land_surface is not None:
        try:
            import xarray as xr

            terrain_grid = xr.open_dataset(terrain_vegetation.get("grid", ""))
        except Exception:
            terrain_grid = None
        if terrain_grid is not None:
            paper_figures["study_area_map"] = plot_study_area_map(
                terrain_grid, config.stations, figures_dir / "study_area_map.png"
            )
            for variable in target_variables:
                paper_figures[f"spatial_error_{variable}"] = plot_spatial_error_map(
                    comparisons, terrain_grid, variable,
                    figures_dir / f"spatial_error_{variable}.png",
                )
    paper_figures["taylor_diagram"] = plot_taylor_diagram(metrics, figures_dir / "taylor_diagram.png")

    vertical_config = config.experiment.get("vertical_validation", {})
    if vertical_config.get("enabled", True):
        levels_m = vertical_config.get("levels_m")
        wrf_source = config.sources.get("wrf_les", {})
        wrf_root = resolve_path(config.root, wrf_source.get("path", ""))
        wrf_files = select_representative_files(
            sorted(wrf_root.glob(wrf_source.get("file_pattern", "wrfout_d05_*"))),
            vertical_config.get("max_wrf_files"),
        )
        profile_sites = {
            site_id: info
            for site_id, info in config.site_registry.items()
            if info.get("lat") is not None and info.get("lon") is not None
        }
        modelled_profiles = collect_wrf_profiles_cached(
            wrf_files,
            profile_sites,
            levels_m=levels_m,
            wrf_timezone=wrf_source.get("timezone", "UTC"),
            cache_dir=output_dir / "cache",
            enabled=vertical_config.get("cache_modelled_profiles", True),
        )
        vertical_outputs = write_vertical_validation_products(
            checked,
            output_dir,
            levels_m=levels_m,
            modelled=modelled_profiles,
        )
    else:
        vertical_outputs = {}

    field_outputs = write_field_products(
        config, comparisons, output_dir, target_variables,
        increment_profile=vertical_outputs.get("increment_profile_frame"),
    )
    catalog_outputs = write_results_catalog(output_dir, root=root)
    return {
        "vertical_validation": vertical_outputs,
        "inventory_detail": inventory_detail,
        "inventory_summary": inventory_summary,
        "device_coverage": device_coverage,
        "source_ablation": source_ablation,
        "stability_validation": stability_validation,
        "nested_cross_validation": nested_cv,
        "terrain_vegetation": terrain_vegetation,
        "boundary_layer": boundary_layer,
        "field_outputs": field_outputs,
        "model_artifacts": model_artifacts,
        "feature_importance": feature_importance_outputs,
        "model_configuration": model_config_path,
        "data_completeness": data_completeness_path,
        "paper_figures": paper_figures,
        "results_catalog": catalog_outputs,
        "feature_contract": feature_contract_path,
        **fusion_outputs,
        "metrics_frame": metrics,
    }
