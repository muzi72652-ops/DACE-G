import unittest

import pandas as pd

from fusion_project.canonical import ensure_canonical_columns
from fusion_project.station_fusion import run_station_model_suite, run_station_residual_fusion


class StationFusionExperimentTest(unittest.TestCase):
    def test_run_station_residual_fusion_compares_wrf_and_fusion_against_obs(self):
        rows = []
        for site_id, obs_offset in [("53910", 2.0), ("Y3227", 2.0)]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
                rows.extend(
                    [
                        {
                            "time_bjt": time,
                            "source": "wrf_les",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp,
                            "unit": "degC",
                        },
                        {
                            "time_bjt": time,
                            "source": "obs_disaster",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp + obs_offset,
                            "unit": "degC",
                            "qc_score": 1.0,
                        },
                    ]
                )
        data = ensure_canonical_columns(pd.DataFrame(rows))

        comparisons, metrics = run_station_residual_fusion(
            data,
            target_variables=["temperature"],
            train_sites=["53910"],
            validation_sites=["Y3227"],
            model_type="mean",
        )

        self.assertEqual({"train", "validation"}, set(metrics["split"]))
        val = metrics[(metrics["split"] == "validation") & (metrics["target_variable"] == "temperature")].iloc[0]
        self.assertLess(val["fusion_rmse"], val["wrf_rmse"])
        self.assertIn("obs_value", comparisons.columns)
        self.assertIn("wrf_value", comparisons.columns)
        self.assertIn("fusion_value", comparisons.columns)
        self.assertIn("fusion_error", comparisons.columns)

    def test_passthrough_model_keeps_wrf_when_residual_model_is_not_skillful(self):
        rows = []
        for site_id, obs_offset in [("53910", 2.0), ("Y3227", 0.0)]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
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
                            "value": wrf_temp + obs_offset,
                            "qc_score": 1.0,
                        },
                    ]
                )
        data = ensure_canonical_columns(pd.DataFrame(rows))

        comparisons, metrics = run_station_residual_fusion(
            data,
            target_variables=["temperature"],
            train_sites=["53910"],
            validation_sites=["Y3227"],
            model_type="passthrough",
        )

        self.assertTrue((comparisons["fusion_value"] == comparisons["wrf_value"]).all())
        val = metrics[(metrics["split"] == "validation") & (metrics["target_variable"] == "temperature")].iloc[0]
        self.assertEqual(0.0, val["fusion_rmse"])

    def test_run_station_model_suite_selects_lowest_validation_rmse(self):
        rows = []
        for site_id, obs_offset in [("53910", 2.0), ("Y3227", 0.0)]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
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
                            "value": wrf_temp + obs_offset,
                            "qc_score": 1.0,
                        },
                    ]
                )
        data = ensure_canonical_columns(pd.DataFrame(rows))

        comparisons, metrics, selection = run_station_model_suite(
            data,
            target_variables=["temperature"],
            train_sites=["53910"],
            validation_sites=["Y3227"],
            model_types=["mean", "passthrough"],
        )

        self.assertEqual(["passthrough"], selection["selected_model"].tolist())
        self.assertEqual({"passthrough"}, set(comparisons["model_type"]))
        self.assertIn("model_type", metrics.columns)

    def test_run_station_residual_fusion_uses_station_feature_frame(self):
        rows = []
        for site_id, shear in [("53910", 1.0), ("Y3227", 3.0)]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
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
                            "value": wrf_temp + shear,
                            "qc_score": 1.0,
                        },
                    ]
                )
        data = ensure_canonical_columns(pd.DataFrame(rows))
        station_features = pd.DataFrame(
            {
                "site_id": ["53910", "Y3227"],
                "wind_shear_0_1000m": [1.0, 3.0],
            }
        )

        comparisons, metrics = run_station_residual_fusion(
            data,
            target_variables=["temperature"],
            train_sites=["53910"],
            validation_sites=["Y3227"],
            model_type="mean",
            station_features=station_features,
        )

        self.assertIn("wind_shear_0_1000m", comparisons.columns)
        self.assertEqual({"train", "validation"}, set(metrics["split"]))


if __name__ == "__main__":
    unittest.main()
