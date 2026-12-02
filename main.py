from __future__ import annotations

from pathlib import Path

from fusion_project.workflow import run_full_project


def main() -> None:
    root = Path(__file__).resolve().parent
    outputs = run_full_project(root=root, output=root / "outputs" / "paper")
    metrics = outputs["metrics_frame"]

    print("DACE-G meteorological fusion workflow completed.")
    print(f"Inventory summary: {outputs['inventory_summary']}")
    print(f"Device coverage: {outputs['device_coverage']}")
    print(f"Comparison table: {outputs['comparisons']}")
    print(f"Metrics table: {outputs['metrics']}")
    print(f"Source ablation: {outputs['source_ablation']}")
    if outputs.get("model_selection"):
        print(f"Model selection: {outputs['model_selection']}")
    if outputs.get("model_artifacts"):
        print(f"Model manifest: {outputs['model_artifacts'].get('manifest')}")
        print(f"Model directory: {outputs['model_artifacts'].get('model_dir')}")
    if outputs.get("results_catalog"):
        print(f"Results catalog CSV: {outputs['results_catalog'].get('csv')}")
        print(f"Results catalog JSON: {outputs['results_catalog'].get('json')}")
    if outputs.get("field_outputs"):
        field_outputs = outputs["field_outputs"]
        print(f"Surface field index: {field_outputs.get('surface_index')}")
        print(f"Field directory: {root / 'outputs' / 'paper' / 'fields'}")
    print(f"Figures directory: {root / 'outputs' / 'paper' / 'figures'}")
    if outputs.get("feature_importance"):
        fi = outputs["feature_importance"]
        print(f"Feature importance CSV: {fi.get('csv')}")
        print(f"Feature importance figures: {fi.get('figures')}")
    if outputs.get("model_configuration"):
        print(f"Model configuration: {outputs['model_configuration']}")
    if outputs.get("data_completeness"):
        print(f"Data completeness: {outputs['data_completeness']}")
    if outputs.get("paper_figures"):
        print(f"Generated figures: {list(outputs['paper_figures'].keys())}")
    print(f"Summary report: {outputs['summary']}")
    print(f"Audit report: {outputs['audit']}")
    if not metrics.empty:
        print("")
        print("Validation core metrics:")
        validation = metrics[metrics["split"] == "validation"]
        if validation.empty:
            validation = metrics
        print(
            validation[
                ["target_variable", "sample_count", "wrf_rmse", "fusion_rmse", "wrf_mae", "fusion_mae"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
