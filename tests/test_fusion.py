import unittest

import numpy as np
import pandas as pd

from fusion_project.evaluation import regression_metrics
from fusion_project.fusion import ResidualFusionModel, apply_physical_constraints


class ResidualFusionTest(unittest.TestCase):
    def test_mean_residual_model_predicts_wrf_plus_learned_residual(self):
        X = pd.DataFrame({"wrf_temperature": [10.0, 11.0, 12.0], "st_elev": [2000, 2100, 2200]})
        obs = pd.Series([12.0, 13.0, 14.0])
        wrf = pd.Series([10.0, 11.0, 12.0])

        model = ResidualFusionModel(target_variable="temperature", model_type="mean")
        model.fit(X, obs, wrf)
        pred = model.predict(X, wrf)

        np.testing.assert_allclose(pred["fusion_value"].to_numpy(), np.array([12.0, 13.0, 14.0]))
        np.testing.assert_allclose(pred["residual_pred"].to_numpy(), np.array([2.0, 2.0, 2.0]))

    def test_physical_constraints_clip_humidity_and_wind(self):
        humidity = apply_physical_constraints("relative_humidity", np.array([-5.0, 50.0, 130.0]))
        wind = apply_physical_constraints("wind_speed", np.array([-1.0, 2.0]))

        np.testing.assert_allclose(humidity, np.array([0.0, 50.0, 100.0]))
        np.testing.assert_allclose(wind, np.array([0.0, 2.0]))

    def test_regression_metrics_compare_wrf_and_fusion(self):
        result = regression_metrics(
            obs=pd.Series([10.0, 12.0, 14.0]),
            wrf=pd.Series([9.0, 10.0, 13.0]),
            fusion=pd.Series([10.0, 12.0, 13.0]),
        )

        self.assertLess(result["fusion_rmse"], result["wrf_rmse"])
        self.assertAlmostEqual(result["fusion_bias"], -1.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
