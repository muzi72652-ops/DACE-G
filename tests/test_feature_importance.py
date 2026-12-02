import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fusion_project.feature_importance import extract_feature_importance, write_feature_importance
from fusion_project.fusion import ResidualFusionModel


class FeatureImportanceTest(unittest.TestCase):
    def test_rf_model_exposes_feature_importances_after_fitting(self):
        np.random.seed(42)
        n = 60
        X = pd.DataFrame({
            "lat": np.random.uniform(35, 36, n),
            "lon": np.random.uniform(106, 107, n),
            "elev": np.random.uniform(1500, 3000, n),
        })
        obs = pd.Series(np.random.uniform(10, 30, n))
        wrf = pd.Series(obs.values + np.random.normal(0, 2, n))

        model = ResidualFusionModel("temperature", model_type="random_forest")
        model.fit(X, obs, wrf)
        importances = model.feature_importances_

        self.assertIsNotNone(importances)
        self.assertEqual(set(importances.keys()), {"lat", "lon", "elev"})
        total = float(sum(importances.values()))
        self.assertAlmostEqual(total, 1.0, places=4)

    def test_mean_model_returns_none_feature_importances(self):
        X = pd.DataFrame({"elev": [100, 200]})
        obs = pd.Series([10.0, 11.0])
        wrf = pd.Series([9.0, 10.0])

        model = ResidualFusionModel("temperature", model_type="mean")
        model.fit(X, obs, wrf)
        self.assertIsNone(model.feature_importances_)

    def test_extract_feature_importance_skips_non_rf_models(self):
        mean_model = ResidualFusionModel("temperature", model_type="mean")
        trained = {
            "temperature": {"model": mean_model, "metadata": {"model_type": "mean"}},
        }
        df = extract_feature_importance(trained)
        self.assertTrue(df.empty)

    def test_write_feature_importance_creates_csv_and_figure(self):
        X = pd.DataFrame({"terrain_height": [1, 2, 3, 4, 5], "vegetation_fraction": [0.2, 0.4, 0.6, 0.8, 1.0]})
        obs = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
        wrf = pd.Series([9.5, 10.5, 11.5, 12.5, 13.5])

        model = ResidualFusionModel("temperature", model_type="random_forest")
        model.fit(X, obs, wrf)
        trained = {
            "temperature": {"model": model, "metadata": {"model_type": "random_forest"}},
        }

        with tempfile.TemporaryDirectory() as tmp:
            result = write_feature_importance(trained, Path(tmp))
            self.assertTrue(result["csv"].exists())
            self.assertGreater(len(result["figures"]), 0)
            self.assertTrue(result["figures"][0].exists())

            df = pd.read_csv(result["csv"])
            self.assertIn("target_variable", df.columns)
            self.assertIn("feature", df.columns)
            self.assertIn("importance", df.columns)
            self.assertEqual(len(df), 2)


if __name__ == "__main__":
    unittest.main()
