import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from fusion_project.workflow import (
    build_source_ablation_metrics,
    load_device_data,
    next_available_path,
    run_full_project,
    select_representative_files,
    write_device_coverage,
    write_source_ablation_metrics,
    write_station_fusion_outputs,
)


class CliOutputTest(unittest.TestCase):
    def test_next_available_path_adds_suffix_when_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qc_sample.csv"
            path.write_text("busy", encoding="utf-8")

            available = next_available_path(path)

            self.assertEqual("qc_sample_1.csv", available.name)

    def test_write_station_fusion_outputs_includes_paper_figures(self):
        comparisons = pd.DataFrame(
            {
                "time_bjt": pd.date_range("2022-07-01 20:00:00", periods=3, freq="h"),
                "site_id": ["Y3227", "Y3227", "Y3227"],
                "target_variable": ["temperature", "temperature", "temperature"],
                "obs_value": [10.0, 11.0, 12.0],
                "wrf_value": [9.0, 10.0, 13.0],
                "fusion_value": [10.0, 11.5, 12.0],
                "wrf_error": [-1.0, -1.0, 1.0],
                "fusion_error": [0.0, 0.5, 0.0],
                "split": ["validation", "validation", "validation"],
            }
        )
        metrics = pd.DataFrame(
            {
                "target_variable": ["temperature"],
                "split": ["validation"],
                "sample_count": [3],
                "wrf_rmse": [1.0],
                "fusion_rmse": [0.2],
                "wrf_mae": [1.0],
                "fusion_mae": [0.17],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_station_fusion_outputs(comparisons, metrics, Path(tmp))

            self.assertTrue(outputs["comparisons"].exists())
            self.assertTrue(outputs["metrics"].exists())
            self.assertTrue(outputs["grouped_validation_metrics"].exists())
            self.assertTrue(outputs["summary"].exists())
            self.assertTrue(any(path.name.endswith(".png") for path in outputs["figures"]))

    def test_write_device_coverage_summarizes_sources_and_variables(self):
        data = pd.DataFrame(
            {
                "source": ["wind_profiler", "wind_profiler", "microwave"],
                "variable": ["wind_speed", "wind_speed", "temperature_profile"],
                "time_bjt": pd.to_datetime(["2022-07-01 20:00", "2022-07-01 20:10", "2022-07-01 21:00"]),
                "site_id": ["53914", "53914", "53916"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_device_coverage(data, Path(tmp))
            text = path.read_text(encoding="utf-8-sig")

            self.assertIn("wind_profiler", text)
            self.assertIn("temperature_profile", text)

    def test_load_device_data_skips_microwave_when_disabled(self):
        config = SimpleNamespace(
            experiment={"devices": {"enabled": True, "max_files_per_source": 1, "microwave_enabled": False}},
            time_range={},
        )
        empty_loader = MagicMock()
        empty_loader.load.return_value = pd.DataFrame()
        with patch("fusion_project.workflow.WindProfilerLoader", return_value=empty_loader), patch(
            "fusion_project.workflow.SonicAnemometerLoader", return_value=empty_loader
        ), patch("fusion_project.workflow.FluxTowerLoader", return_value=empty_loader), patch(
            "fusion_project.workflow.MicrowaveRadiometerLoader"
        ) as microwave_loader:
            result = load_device_data(config)

        self.assertTrue(result.empty)
        microwave_loader.assert_not_called()

    def test_select_representative_files_keeps_start_middle_end(self):
        files = [Path(f"wrfout_{index:02d}") for index in range(5)]

        selected = select_representative_files(files, 3)

        self.assertEqual([files[0], files[2], files[4]], selected)

    def test_write_source_ablation_metrics_includes_wrf_and_selected_fusion_rows(self):
        metrics = pd.DataFrame(
            {
                "target_variable": ["temperature"],
                "split": ["validation"],
                "wrf_rmse": [2.0],
                "fusion_rmse": [1.0],
                "wrf_mae": [1.5],
                "fusion_mae": [0.8],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_source_ablation_metrics(metrics, Path(tmp), loaded_sources=["wind_profiler"])
            text = path.read_text(encoding="utf-8-sig")

            self.assertIn("WRF only", text)
            self.assertIn("WRF + 自动站残差", text)
            self.assertIn("WRF + 自动站 + wind_profiler", text)

    def test_build_source_ablation_metrics_retrains_for_each_source_subset(self):
        rows = []
        for site_id in ["53910", "Y3227"]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
                aux_value = float(hour + 1)
                rows.extend(
                    [
                        {
                            "time_bjt": time,
                            "source": "wrf_les",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp,
                        },
                        {
                            "time_bjt": time,
                            "source": "obs_disaster",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp + aux_value,
                            "qc_score": 1.0,
                        },
                        {
                            "time_bjt": time,
                            "source": "sonic",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": aux_value,
                            "qc_score": 1.0,
                        },
                    ]
                )

        def fake_model_suite(data, **kwargs):
            self.assertIn("station_features", kwargs)
            sources = set(data["source"])
            fusion_rmse = 0.5 if "sonic" in sources else 1.5
            metrics = pd.DataFrame(
                {
                    "target_variable": ["temperature"],
                    "split": ["validation"],
                    "model_type": ["mean"],
                    "sample_count": [3],
                    "wrf_rmse": [2.0],
                    "fusion_rmse": [fusion_rmse],
                    "wrf_mae": [1.8],
                    "fusion_mae": [fusion_rmse],
                    "wrf_bias": [-1.0],
                    "fusion_bias": [0.0],
                    "wrf_r2": [0.0],
                    "fusion_r2": [0.5],
                }
            )
            selection = pd.DataFrame(
                {
                    "target_variable": ["temperature"],
                    "selected_model": ["mean"],
                    "selected_rmse": [fusion_rmse],
                    "wrf_rmse": [2.0],
                }
            )
            return pd.DataFrame(), metrics, selection

        with patch("fusion_project.workflow.run_station_model_suite", side_effect=fake_model_suite) as suite:
            station_features = pd.DataFrame({"site_id": ["53910", "Y3227"], "terrain_height": [1.0, 2.0]})
            ablation = build_source_ablation_metrics(
                pd.DataFrame(rows),
                target_variables=["temperature"],
                train_sites=["53910"],
                validation_sites=["Y3227"],
                auxiliary_sources=["sonic"],
                model_types=["mean", "random_forest"],
                station_features=station_features,
            )

        experiments = set(ablation["experiment"])
        self.assertIn("WRF only", experiments)
        self.assertIn("WRF + 自动站残差", experiments)
        self.assertIn("WRF + 自动站 + sonic", experiments)
        self.assertEqual(2, suite.call_count)
        self.assertIs(station_features, suite.call_args_list[0].kwargs["station_features"])
        self.assertEqual({"obs_disaster", "wrf_les"}, set(suite.call_args_list[0].args[0]["source"]))
        self.assertEqual({"obs_disaster", "wrf_les", "sonic"}, set(suite.call_args_list[1].args[0]["source"]))
        sonic_row = ablation[
            ablation["experiment"].eq("WRF + 自动站 + sonic")
            & ablation["target_variable"].eq("temperature")
        ].iloc[0]
        station_row = ablation[
            ablation["experiment"].eq("WRF + 自动站残差")
            & ablation["target_variable"].eq("temperature")
        ].iloc[0]
        self.assertEqual("evaluated", sonic_row["status"])
        self.assertEqual("sonic", sonic_row["included_sources"])
        self.assertLess(sonic_row["fusion_rmse"], station_row["fusion_rmse"])

    def test_run_full_project_writes_inventory_and_fusion_outputs(self):
        config = SimpleNamespace(
            root=Path("."),
            experiment={
                "fusion": {"target_variables": ["temperature"], "default_model": "auto"},
                "field": {"enabled": True, "agl_levels_m": [0, 1000], "spatial_adjustment": {"radius_km": 30}},
                "stability": {"enabled": True, "model_types": ["mean"], "time_blocks": 2},
            },
            stations={"A": {}, "B": {}},
            instrument_sites={},
            site_registry={"A": {}, "B": {}},
            variables={},
            sources={},
            time_range={},
        )
        detail = pd.DataFrame({"raw_path": ["a"]})
        summary = pd.DataFrame({"source": ["obs"], "file_count": [1]})
        canonical = pd.DataFrame({"site_id": ["A"]})
        comparisons = pd.DataFrame({"target_variable": ["temperature"]})
        metrics = pd.DataFrame({"target_variable": ["temperature"]})
        selection = pd.DataFrame({"target_variable": ["temperature"], "selected_model": ["mean"]})
        qc_controller = MagicMock()
        qc_controller.apply.return_value = canonical

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "paper"
            field_outputs = {"surface_index": output_dir / "fields" / "surface_field_index.csv"}
            terrain_outputs = {
                "grid": output_dir / "terrain_vegetation_grid.nc",
                "station_features": output_dir / "terrain_vegetation_station_features.csv",
            }
            boundary_outputs = {
                "grid": output_dir / "boundary_layer_features_grid.nc",
                "station_features": output_dir / "boundary_layer_features_station.csv",
            }
            stability_output = output_dir / "stability_validation_metrics.csv"
            wrf_land_surface = object()
            wrf_boundary_layer = object()
            station_features = pd.DataFrame({"site_id": ["A", "B"], "terrain_height": [1.0, 2.0]})
            with ExitStack() as stack:
                stack.enter_context(patch("fusion_project.workflow.load_project_config", return_value=config))
                stack.enter_context(patch("fusion_project.workflow.build_inventory", return_value=(detail, summary)))
                stack.enter_context(patch("fusion_project.workflow.split_site_lists", return_value=(["A"], ["B"])))
                obs_loader = stack.enter_context(patch("fusion_project.workflow.DisasterObsLoader"))
                wrf_loader = stack.enter_context(patch("fusion_project.workflow.WRFPointLoader"))
                qc_cls = stack.enter_context(patch("fusion_project.workflow.QualityController"))
                stack.enter_context(patch("fusion_project.workflow.load_device_data", return_value=canonical))
                run_model_suite = stack.enter_context(
                    patch("fusion_project.workflow.run_station_model_suite", return_value=(comparisons, metrics, selection))
                )
                write_station_outputs = stack.enter_context(
                    patch(
                        "fusion_project.workflow.write_station_fusion_outputs",
                        return_value={
                            "comparisons": output_dir / "station_fusion_comparisons.csv",
                            "metrics": output_dir / "station_fusion_metrics.csv",
                            "grouped_validation_metrics": output_dir / "grouped_validation_metrics.csv",
                            "model_selection": output_dir / "model_selection.csv",
                        },
                    )
                )
                stack.enter_context(patch("fusion_project.workflow.load_wrf_land_surface_dataset", return_value=wrf_land_surface))
                build_station_features = stack.enter_context(
                    patch("fusion_project.workflow.build_station_feature_frame", return_value=station_features)
                )
                write_terrain_outputs = stack.enter_context(
                    patch("fusion_project.workflow.write_terrain_vegetation_products", return_value=terrain_outputs)
                )
                stack.enter_context(patch("fusion_project.workflow.load_wrf_boundary_layer_dataset", return_value=wrf_boundary_layer))
                write_boundary_outputs = stack.enter_context(
                    patch("fusion_project.workflow.write_boundary_layer_products", return_value=boundary_outputs)
                )
                write_field_outputs = stack.enter_context(patch("fusion_project.workflow.write_field_products", return_value=field_outputs))
                stack.enter_context(patch("fusion_project.workflow.train_final_station_models", return_value=({}, pd.DataFrame())))
                stack.enter_context(patch("fusion_project.workflow.write_model_artifacts", return_value={}))
                stack.enter_context(patch("fusion_project.workflow.build_stability_validation_metrics", return_value=pd.DataFrame()))
                stack.enter_context(patch("fusion_project.workflow.write_stability_validation_metrics", return_value=stability_output))
                stack.enter_context(patch("fusion_project.workflow.write_results_catalog", return_value={}))
                obs_loader.return_value.load.return_value = canonical
                wrf_loader.return_value.load.return_value = canonical
                qc_cls.from_variable_registry.return_value = qc_controller

                outputs = run_full_project(root=Path(tmp), output=output_dir)

            self.assertTrue(outputs["inventory_detail"].exists())
            self.assertTrue(outputs["inventory_summary"].exists())
            build_station_features.assert_called_once()
            self.assertIs(station_features, run_model_suite.call_args.kwargs["station_features"])
            write_station_outputs.assert_called_once()
            self.assertIs(write_station_outputs.call_args.args[0], comparisons)
            self.assertIs(write_station_outputs.call_args.args[1], metrics)
            self.assertEqual(output_dir, write_station_outputs.call_args.args[2])
            self.assertIs(write_station_outputs.call_args.args[3], selection)
            write_terrain_outputs.assert_called_once()
            self.assertIs(wrf_land_surface, write_terrain_outputs.call_args.args[0])
            self.assertEqual(config.stations, write_terrain_outputs.call_args.args[1])
            self.assertEqual(output_dir, write_terrain_outputs.call_args.args[2])
            write_boundary_outputs.assert_called_once()
            self.assertIs(wrf_boundary_layer, write_boundary_outputs.call_args.args[0])
            self.assertEqual(config.stations, write_boundary_outputs.call_args.args[1])
            self.assertEqual(output_dir, write_boundary_outputs.call_args.args[2])
            write_field_outputs.assert_called_once()
            self.assertEqual(field_outputs, outputs["field_outputs"])
            self.assertEqual(terrain_outputs, outputs["terrain_vegetation"])
            self.assertEqual(boundary_outputs, outputs["boundary_layer"])
            self.assertEqual(stability_output, outputs["stability_validation"])


if __name__ == "__main__":
    unittest.main()
