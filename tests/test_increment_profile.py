import unittest

import numpy as np
import pandas as pd

from fusion_project.vertical_profiles import (
    gate_profile_by_skill,
    LEGACY_DECAY_SCALE_M,
    apply_vertical_increment_profile,
    fit_vertical_increment_profile,
    legacy_decay_weights,
    pair_profiles_with_model,
)

LEVELS = [100.0, 1000.0, 2000.0]


def _paired(betas, n=40, seed=0, variable="temperature"):
    """Synthetic pairs whose increment at each level is beta * reference increment."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2022-07-02 00:00", periods=n, freq="6min")
    reference = rng.normal(scale=2.0, size=n)
    rows = []
    for level, beta in zip(LEVELS, betas):
        for t, ref in zip(times, reference):
            rows.append(
                dict(time_bjt=t, site_id="53914", target_variable=variable,
                     level_m=level, increment=beta * ref)
            )
    return pd.DataFrame(rows)


class LegacyDecayTest(unittest.TestCase):
    def test_weights_match_the_documented_formula(self):
        np.testing.assert_allclose(
            legacy_decay_weights([0.0, LEGACY_DECAY_SCALE_M]), [1.0, np.exp(-1.0)]
        )

    def test_legacy_weights_can_never_change_sign(self):
        """The reason it is wrong: measured bias reverses sign with height."""
        self.assertTrue((legacy_decay_weights([0, 500, 1000, 2000, 3000]) > 0).all())


class FitIncrementProfileTest(unittest.TestCase):
    def test_recovers_the_generating_coefficients(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, -0.8]))
        beta = profile.set_index("level_m")["beta"]
        self.assertAlmostEqual(beta.loc[100.0], 1.0, places=6)
        self.assertAlmostEqual(beta.loc[1000.0], 0.5, places=6)
        self.assertAlmostEqual(beta.loc[2000.0], -0.8, places=6)

    def test_sign_reversal_is_representable(self):
        """exp(-z/1500) cannot produce this; the fitted beta must."""
        profile = fit_vertical_increment_profile(_paired([1.0, -0.3, -0.9]))
        aloft = profile[profile["level_m"] == 2000.0].iloc[0]
        self.assertLess(aloft["beta"], 0.0)
        self.assertGreater(aloft["legacy_decay_weight"], 0.0)

    def test_reports_sample_size_and_effective_sample_size(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, 0.2]))
        self.assertTrue((profile["n"] == 40).all())
        self.assertIn("n_eff", profile.columns)
        self.assertTrue((profile["n_eff"] <= profile["n"]).all())
        self.assertTrue((profile["site_count"] == 1).all())

    def test_levels_with_too_few_samples_are_skipped(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, 0.2], n=4), min_samples=8)
        self.assertTrue(profile.empty)

    def test_empty_input_returns_declared_columns(self):
        profile = fit_vertical_increment_profile(pd.DataFrame())
        self.assertIn("beta", profile.columns)
        self.assertTrue(profile.empty)


class ApplyIncrementProfileTest(unittest.TestCase):
    def test_surface_field_is_scaled_per_level(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, -0.8]))
        surface = np.full((1, 4, 5), 2.0)
        field = apply_vertical_increment_profile(surface, profile, "temperature", LEVELS)
        self.assertEqual(field.shape, (1, 3, 4, 5))
        np.testing.assert_allclose(field[0, 0], 2.0, atol=1e-6)
        np.testing.assert_allclose(field[0, 2], -1.6, atol=1e-6)

    def test_correction_flips_sign_aloft_unlike_the_legacy_decay(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.2, -0.7]))
        surface = np.full((1, 2, 2), 3.0)
        field = apply_vertical_increment_profile(surface, profile, "temperature", LEVELS)
        legacy = surface[:, None] * legacy_decay_weights(LEVELS).reshape(1, -1, 1, 1)
        self.assertLess(field[0, 2].mean(), 0.0)
        self.assertGreater(legacy[0, 2].mean(), 0.0)

    def test_unfitted_levels_get_no_increment(self):
        """Holdout shows the legacy decay is worse than nothing at several levels."""
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, -0.8]))
        surface = np.full((1, 2, 2), 1.0)
        field = apply_vertical_increment_profile(surface, profile, "temperature", [100.0, 5000.0])
        np.testing.assert_allclose(field[0, 1], 0.0)

    def test_unfitted_levels_can_opt_into_the_legacy_decay(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, -0.8]))
        surface = np.full((1, 2, 2), 1.0)
        field = apply_vertical_increment_profile(
            surface, profile, "temperature", [100.0, 5000.0], fallback="legacy"
        )
        np.testing.assert_allclose(field[0, 1], np.exp(-5000.0 / LEGACY_DECAY_SCALE_M), atol=1e-9)

    def test_unknown_variable_yields_no_increment(self):
        profile = fit_vertical_increment_profile(_paired([1.0, 0.5, -0.8]))
        surface = np.full((1, 2, 2), 1.0)
        field = apply_vertical_increment_profile(surface, profile, "wind_speed", LEVELS)
        np.testing.assert_allclose(field[0, 2], 0.0)


class PairProfilesTest(unittest.TestCase):
    def test_increment_is_observation_minus_model(self):
        times = pd.date_range("2022-07-02 00:00", periods=3, freq="6min")
        obs = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="temperature", level_m=100.0, value=10.0)
            for t in times
        ])
        mod = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="temperature", level_m=100.0, wrf_value=12.0)
            for t in times
        ])
        paired = pair_profiles_with_model(obs, mod)
        np.testing.assert_allclose(paired["increment"], -2.0)

    def test_wind_direction_increment_wraps(self):
        times = pd.date_range("2022-07-02 00:00", periods=3, freq="6min")
        obs = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="wind_direction", level_m=100.0, value=10.0)
            for t in times
        ])
        mod = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="wind_direction", level_m=100.0, wrf_value=350.0)
            for t in times
        ])
        paired = pair_profiles_with_model(obs, mod)
        np.testing.assert_allclose(paired["increment"], 20.0)




class SkillGateTest(unittest.TestCase):
    def _profile(self):
        return fit_vertical_increment_profile(_paired([1.0, 0.5, -0.8]))

    def _holdout(self, fitted_rmses):
        return pd.DataFrame([
            dict(target_variable="temperature", level_m=lv, rmse_none=2.0, rmse_fitted=r)
            for lv, r in zip(LEVELS, fitted_rmses)
        ])

    def test_levels_beating_the_no_correction_baseline_are_trusted(self):
        gated = gate_profile_by_skill(self._profile(), self._holdout([1.0, 3.0, 0.5]))
        trusted = gated.set_index("level_m")["trusted"]
        self.assertTrue(trusted.loc[100.0])
        self.assertFalse(trusted.loc[1000.0])   # worse than doing nothing
        self.assertTrue(trusted.loc[2000.0])

    def test_levels_absent_from_the_holdout_are_untrusted(self):
        holdout = self._holdout([1.0, 3.0, 0.5]).iloc[:1]
        gated = gate_profile_by_skill(self._profile(), holdout)
        self.assertEqual(gated["trusted"].sum(), 1)

    def test_missing_holdout_trusts_nothing(self):
        gated = gate_profile_by_skill(self._profile(), pd.DataFrame())
        self.assertFalse(gated["trusted"].any())

    def test_untrusted_levels_get_no_increment_by_default(self):
        gated = gate_profile_by_skill(self._profile(), self._holdout([1.0, 3.0, 0.5]))
        surface = np.full((1, 2, 2), 4.0)
        field = apply_vertical_increment_profile(surface, gated, "temperature", LEVELS)
        np.testing.assert_allclose(field[0, 1], 0.0)      # gated out
        np.testing.assert_allclose(field[0, 0], 4.0, atol=1e-6)

    def test_legacy_fallback_is_opt_in(self):
        gated = gate_profile_by_skill(self._profile(), self._holdout([1.0, 3.0, 0.5]))
        surface = np.full((1, 2, 2), 4.0)
        field = apply_vertical_increment_profile(surface, gated, "temperature", LEVELS, fallback="legacy")
        expected = 4.0 * np.exp(-1000.0 / LEGACY_DECAY_SCALE_M)
        np.testing.assert_allclose(field[0, 1], expected, atol=1e-9)

    def test_margin_requires_a_clear_win(self):
        gated = gate_profile_by_skill(self._profile(), self._holdout([1.9, 1.0, 0.5]), margin=0.2)
        self.assertFalse(gated.set_index("level_m")["trusted"].loc[100.0])

    def test_a_win_inside_the_default_margin_is_not_enough(self):
        """A 1% RMSE reduction on one 48 h case is noise, not skill."""
        gated = gate_profile_by_skill(self._profile(), self._holdout([1.98, 1.0, 0.5]))
        trusted = gated.set_index("level_m")["trusted"]
        self.assertFalse(trusted.loc[100.0])
        self.assertTrue(trusted.loc[1000.0])

    def test_the_n_eff_floor_is_off_by_default(self):
        """A model temperature bias is a smooth day-scale excursion, so every
        temperature level reports n_eff near 1 out of ~1,200 raw samples. Enabling the
        floor by default would reject the eight levels where the fitted profile halves
        the error -- the dataset's clearest result -- on a property of the dataset."""
        holdout = self._holdout([0.5, 0.5, 0.5])
        holdout["n_eff"] = [1.0, 1.0, 1.0]
        self.assertTrue(gate_profile_by_skill(self._profile(), holdout)["trusted"].all())

    def test_the_n_eff_floor_rejects_short_series_when_enabled(self):
        holdout = self._holdout([0.5, 0.5, 0.5])
        holdout["n_eff"] = [1.5, 40.0, 40.0]
        trusted = gate_profile_by_skill(
            self._profile(), holdout, min_n_eff=10.0
        ).set_index("level_m")["trusted"]
        self.assertFalse(trusted.loc[100.0])
        self.assertTrue(trusted.loc[1000.0])

    def test_gate_records_why_each_level_was_rejected(self):
        holdout = self._holdout([1.98, 3.0, 0.5])
        holdout["n_eff"] = [40.0, 1.0, 40.0]
        reasons = gate_profile_by_skill(
            self._profile(), holdout, min_n_eff=10.0
        ).set_index("level_m")["gate_reason"]
        self.assertEqual(reasons.loc[100.0], "no_margin_over_baseline")
        self.assertEqual(reasons.loc[1000.0], "n_eff_too_small")
        self.assertEqual(reasons.loc[2000.0], "passed")


if __name__ == "__main__":
    unittest.main()
