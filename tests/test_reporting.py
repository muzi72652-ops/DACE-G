import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fusion_project.reporting import (
    add_recommended_estimate,
    create_paper_outputs,
    write_grouped_validation_metrics,
    write_project_audit,
)


class ReportingTest(unittest.TestCase):
    def test_create_paper_outputs_writes_figures_and_summary(self):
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
            outputs = create_paper_outputs(comparisons, metrics, Path(tmp))

            self.assertTrue(outputs["summary"].exists())
            self.assertTrue(any(path.name.endswith(".png") for path in outputs["figures"]))

    def test_create_paper_outputs_includes_grouped_mechanism_summary(self):
        comparisons = pd.DataFrame(
            {
                "time_bjt": pd.date_range("2022-07-01 20:00:00", periods=2, freq="h"),
                "site_id": ["Y3227", "Y3228"],
                "target_variable": ["temperature", "temperature"],
                "obs_value": [10.0, 12.0],
                "wrf_value": [8.0, 15.0],
                "fusion_value": [9.5, 12.5],
                "split": ["validation", "validation"],
            }
        )
        metrics = pd.DataFrame(
            {
                "target_variable": ["temperature"],
                "split": ["validation"],
                "sample_count": [2],
                "wrf_rmse": [2.55],
                "fusion_rmse": [0.5],
            }
        )
        grouped = pd.DataFrame(
            {
                "group_feature": ["terrain_height"],
                "group_feature_zh": ["地形高度"],
                "group_label": ["high"],
                "target_variable": ["temperature"],
                "sample_count": [2],
                "rmse_reduction_pct": [45.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            outputs = create_paper_outputs(comparisons, metrics, Path(tmp), grouped_metrics=grouped)
            text = outputs["summary"].read_text(encoding="utf-8")

            self.assertIn("地形/植被/风切变分组", text)
            self.assertIn("地形高度", text)

    def test_summary_marks_equal_rmse_as_unchanged(self):
        comparisons = pd.DataFrame(
            {
                "time_bjt": pd.date_range("2022-07-01 20:00:00", periods=1, freq="h"),
                "site_id": ["Y3227"],
                "target_variable": ["station_pressure"],
                "obs_value": [900.0],
                "wrf_value": [899.0],
                "fusion_value": [899.0],
                "split": ["validation"],
            }
        )
        metrics = pd.DataFrame(
            {
                "target_variable": ["station_pressure"],
                "split": ["validation"],
                "sample_count": [1],
                "wrf_rmse": [1.0],
                "fusion_rmse": [1.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            outputs = create_paper_outputs(comparisons, metrics, Path(tmp))
            text = outputs["summary"].read_text(encoding="utf-8")

            self.assertIn("持平", text)

    def test_add_recommended_estimate_uses_better_validation_method_by_variable(self):
        comparisons = pd.DataFrame(
            {
                "target_variable": ["temperature", "station_pressure"],
                "obs_value": [10.0, 900.0],
                "wrf_value": [8.0, 899.0],
                "fusion_value": [9.5, 895.0],
            }
        )
        metrics = pd.DataFrame(
            {
                "target_variable": ["temperature", "station_pressure"],
                "split": ["validation", "validation"],
                "wrf_rmse": [2.0, 1.0],
                "fusion_rmse": [0.5, 5.0],
            }
        )

        recommended = add_recommended_estimate(comparisons, metrics)

        self.assertEqual(["fusion", "wrf"], recommended["recommended_source"].tolist())
        self.assertEqual([9.5, 899.0], recommended["recommended_value"].tolist())

    def test_write_grouped_validation_metrics_summarizes_explanatory_groups(self):
        comparisons = pd.DataFrame(
            {
                "site_id": ["A", "B", "C", "D"],
                "target_variable": ["temperature"] * 4,
                "split": ["validation"] * 4,
                "obs_value": [10.0, 11.0, 12.0, 13.0],
                "wrf_value": [8.0, 9.0, 15.0, 16.0],
                "fusion_value": [9.5, 10.5, 12.5, 13.5],
                "terrain_height": [1800.0, 1900.0, 2600.0, 2700.0],
                "vegetation_fraction": [20.0, 30.0, 70.0, 80.0],
                "wind_shear_0_1000m": [0.002, 0.003, 0.010, 0.011],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_grouped_validation_metrics(comparisons, Path(tmp))
            result = pd.read_csv(path, encoding="utf-8-sig")

        self.assertIn("group_feature", result.columns)
        self.assertIn("rmse_reduction_pct", result.columns)
        self.assertIn("terrain_height", set(result["group_feature"]))
        self.assertIn("vegetation_fraction", set(result["group_feature"]))
        self.assertIn("wind_shear_abs_0_1000m", set(result["group_feature"]))
        self.assertTrue((result["fusion_rmse"] <= result["wrf_rmse"]).all())

    def test_write_project_audit_records_unskillful_variables_and_next_steps(self):
        metrics = pd.DataFrame(
            {
                "target_variable": ["temperature", "station_pressure"],
                "split": ["validation", "validation"],
                "wrf_rmse": [2.0, 1.0],
                "fusion_rmse": [0.5, 5.0],
            }
        )
        selection = pd.DataFrame(
            {
                "target_variable": ["temperature", "station_pressure"],
                "selected_model": ["random_forest", "passthrough"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_project_audit(metrics, selection, Path(tmp) / "audit.md")

            text = path.read_text(encoding="utf-8")
            self.assertIn("station_pressure", text)
            self.assertIn("passthrough", text)
            self.assertIn("后续优化", text)


if __name__ == "__main__":
    unittest.main()
