import unittest

import pandas as pd

from fusion_project.canonical import ensure_canonical_columns
from fusion_project.stability_validation import build_stability_validation_metrics


class StabilityValidationTest(unittest.TestCase):
    def test_build_stability_validation_metrics_adds_station_and_time_folds(self):
        rows = []
        for site_id, offset in [("53910", 2.0), ("Y3227", 2.0), ("Y3301", 1.0)]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0, 13.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
                rows.extend(
                    [
                        {
                            "time_bjt": time,
                            "source": "wrf_les",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp,
                            "qc_score": 1.0,
                        },
                        {
                            "time_bjt": time,
                            "source": "obs_disaster",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp + offset,
                            "qc_score": 1.0,
                        },
                    ]
                )
        data = ensure_canonical_columns(pd.DataFrame(rows))

        metrics = build_stability_validation_metrics(
            data,
            target_variables=["temperature"],
            candidate_sites=["53910", "Y3227", "Y3301"],
            model_types=["mean", "passthrough"],
            time_blocks=2,
        )

        self.assertFalse(metrics.empty)
        self.assertEqual({"leave_one_station", "time_block"}, set(metrics["fold_type"]))
        self.assertIn("selected_for_fold", metrics.columns)
        self.assertIn("rmse_reduction_pct", metrics.columns)


if __name__ == "__main__":
    unittest.main()
