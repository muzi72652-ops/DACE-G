from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fusion_project.config import load_project_config
from fusion_project.loaders import DisasterObsLoader, WindProfilerLoader, WRFPointLoader
from fusion_project.pipeline import build_inventory, qc_summary
from fusion_project.qc import QualityController
from fusion_project.results_catalog import query_results_catalog
from fusion_project.station_fusion import run_station_model_suite, run_station_residual_fusion, split_site_lists
from fusion_project.workflow import (
    build_source_ablation_metrics,
    load_device_data,
    next_available_path,
    run_full_project,
    select_representative_files,
    write_csv_with_fallback,
    write_device_coverage,
    write_source_ablation_metrics,
    write_station_fusion_outputs,
)


_select_representative_files = select_representative_files


def command_inventory(args) -> None:
    config = load_project_config(args.experiment, root=args.root)
    detail, summary = build_inventory(config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_with_fallback(detail, output_dir / "inventory_detail.csv")
    write_csv_with_fallback(summary, output_dir / "inventory_summary.csv")
    print(summary.to_string(index=False))


def command_qc_sample(args) -> None:
    config = load_project_config(args.experiment, root=args.root)
    obs = DisasterObsLoader(config).load(station_ids=args.station, max_files=args.max_files)
    profiler = WindProfilerLoader(config).load(max_files=args.max_profiler_files) if args.include_profiler else None
    data = obs if profiler is None else pd.concat([obs, profiler], ignore_index=True)
    controller = QualityController.from_variable_registry(config.variables)
    checked = controller.apply(data)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        checked.to_parquet(output_dir / "qc_sample.parquet", index=False)
    except Exception:
        written = write_csv_with_fallback(checked, output_dir / "qc_sample.csv")
        print(f"QC sample written to {written}")
    summary = qc_summary(checked, controller)
    write_csv_with_fallback(summary, output_dir / "qc_summary.csv")
    print(summary.to_string(index=False))


def command_station_fusion(args) -> None:
    config = load_project_config(args.experiment, root=args.root)
    train_sites, validation_sites = split_site_lists(config.stations)
    if args.train_sites:
        train_sites = args.train_sites
    if args.validation_sites:
        validation_sites = args.validation_sites
    station_ids = sorted(set(train_sites + validation_sites))

    obs = DisasterObsLoader(config).load(station_ids=station_ids, max_files=args.max_obs_files)
    wrf = WRFPointLoader(config).load(station_ids=station_ids, max_files=args.max_wrf_files)
    data = pd.concat([obs, wrf], ignore_index=True)
    controller = QualityController.from_variable_registry(config.variables)
    checked = controller.apply(data)

    target_variables = args.variables or config.experiment.get("fusion", {}).get("target_variables", [])
    if args.model == "auto":
        comparisons, metrics, selection = run_station_model_suite(
            checked,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
        )
    else:
        comparisons, metrics = run_station_residual_fusion(
            checked,
            target_variables=target_variables,
            train_sites=train_sites,
            validation_sites=validation_sites,
            model_type=args.model,
        )
        selection = pd.DataFrame()

    outputs = write_station_fusion_outputs(comparisons, metrics, args.output, selection)
    print(f"Comparison table written to {outputs['comparisons']}")
    print(f"Metrics table written to {outputs['metrics']}")
    if outputs.get("model_selection"):
        print(f"Model selection table written to {outputs['model_selection']}")
    print(f"Project audit written to {outputs['audit']}")
    print(f"Paper summary written to {outputs['summary']}")
    print(f"Paper figures written to {Path(args.output) / 'figures'}")
    if metrics.empty:
        print("No metrics generated. Check station overlap, time range, and target variables.")
    else:
        print(metrics.to_string(index=False))


def command_results(args) -> None:
    root = Path(args.root)
    catalog_path = root / args.catalog
    if not catalog_path.exists():
        raise SystemExit(f"Results catalog not found: {catalog_path}. Run main.py first.")
    result = query_results_catalog(catalog_path, kind=args.kind, variable=args.variable)
    if result.empty:
        print("No matching artifacts.")
        return
    columns = ["category", "variable", "artifact_id", "path", "paper_use"]
    print(result[columns].to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Liupan high-resolution meteorological fusion toolkit")
    parser.add_argument("--root", default=".", help="Project root")
    parser.add_argument("--experiment", default="configs/liupan_les256_48h.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    inv = sub.add_parser("inventory", help="Scan raw data assets and write inventory CSV files")
    inv.add_argument("--output", default="outputs/reports")
    inv.set_defaults(func=command_inventory)

    qc = sub.add_parser("qc-sample", help="Load a small station sample and produce QC-ready canonical data")
    qc.add_argument("--station", nargs="+", default=["53910"])
    qc.add_argument("--max-files", type=int, default=1)
    qc.add_argument("--include-profiler", action="store_true")
    qc.add_argument("--max-profiler-files", type=int, default=5)
    qc.add_argument("--output", default="outputs/reports")
    qc.set_defaults(func=command_qc_sample)

    fusion = sub.add_parser("station-fusion", help="Train station residual fusion and compare WRF/fusion against observations")
    fusion.add_argument("--train-sites", nargs="+")
    fusion.add_argument("--validation-sites", nargs="+")
    fusion.add_argument("--variables", nargs="+")
    fusion.add_argument("--model", default="auto", choices=["auto", "random_forest", "mean", "passthrough"])
    fusion.add_argument("--max-obs-files", type=int, default=None)
    fusion.add_argument("--max-wrf-files", type=int, default=None)
    fusion.add_argument("--output", default="outputs/fusion")
    fusion.set_defaults(func=command_station_fusion)

    results = sub.add_parser("results", help="Query paper-ready output artifacts")
    results.add_argument("--catalog", default="outputs/paper/results_catalog.csv")
    results.add_argument(
        "--kind",
        choices=["metrics", "comparison", "ablation", "stability", "mechanism", "inventory", "feature", "field", "model", "figure"],
    )
    results.add_argument("--variable")
    results.set_defaults(func=command_results)
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
