import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fusion_project.fusion import PhysicsInformedMLPRegressor, ResidualFusionModel
from fusion_project.station_fusion import feature_columns


class PhysicsInformedPilotTest(unittest.TestCase):
    def test_numpy_backend_records_actual_optimizer(self):
        X, obs, wrf = self._data()
        model = PhysicsInformedMLPRegressor("relative_humidity", epochs=2)
        with patch.object(model, "_require_torch", side_effect=ImportError("forced numpy test")):
            model.fit(X, obs - wrf, wrf)
        self.assertEqual(model._backend_, "numpy")
        self.assertEqual(model.optimizer_name_, "full_batch_gradient_descent")

    def _data(self, n=32):
        rng = np.random.default_rng(7)
        temperature = 15.0 + rng.normal(0, 2, n)
        pressure = 820.0 + rng.normal(0, 3, n)
        q = np.clip(0.006 + rng.normal(0, 0.0005, n), 1e-4, 0.03)  # WRF Q2 mixing ratio
        wrf_rh = 55.0 + rng.normal(0, 4, n)
        residual = 4.0 - 0.1 * (temperature - 15.0) + rng.normal(0, 0.5, n)
        obs = wrf_rh + residual
        X = pd.DataFrame({
            "wrf_les_temperature": temperature,
            "wrf_les_station_pressure": pressure,
            "wrf_les_specific_humidity": q,
            "wrf_les_relative_humidity": wrf_rh,
            "lat": 35.5 + rng.normal(0, 0.01, n),
        })
        return X, pd.Series(obs), pd.Series(wrf_rh)

    def test_physics_loss_is_explicit_and_finite(self):
        X, obs, wrf = self._data()
        model = PhysicsInformedMLPRegressor(
            "relative_humidity", lambda_phys=0.2, epochs=20, random_state=3
        )
        model.fit(X, obs - wrf, wrf)
        self.assertEqual(model.physics_loss_kind_, "surface_thermodynamic_consistency")
        self.assertEqual(set(model.REQUIRED_CONTEXT).intersection(X.columns), set(model.REQUIRED_CONTEXT))
        self.assertEqual(len(model.loss_history_), 1)
        self.assertTrue(np.isfinite(list(model.loss_history_[0].values())).all())
        pred = model.predict(X)
        self.assertTrue(np.isfinite(pred).all())

    def test_lambda_zero_is_observation_only_but_same_contract(self):
        X, obs, wrf = self._data()
        model = PhysicsInformedMLPRegressor(
            "relative_humidity", lambda_phys=0.0, epochs=10, random_state=4
        )
        model.fit(X, obs - wrf, wrf)
        losses = model.loss_history_[0]
        self.assertAlmostEqual(losses["total_loss"], losses["observation_loss"], places=7)
        self.assertGreaterEqual(losses["physical_loss"], 0.0)

    def test_residual_fusion_model_rejects_missing_physical_state(self):
        X, obs, wrf = self._data()
        X = X.drop(columns=["wrf_les_specific_humidity"])
        model = ResidualFusionModel("relative_humidity", "physics_informed_mlp")
        with self.assertRaises(ValueError):
            model.fit(X, obs, wrf)

    def test_specific_humidity_is_context_not_default_predictor(self):
        X, _, _ = self._data(n=4)
        selected = feature_columns(X)
        self.assertNotIn("wrf_les_specific_humidity", selected)
        self.assertIn("wrf_les_temperature", selected)


if __name__ == "__main__":
    unittest.main()
