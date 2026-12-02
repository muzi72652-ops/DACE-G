import unittest

import numpy as np
import pandas as pd

from fusion_project.features import canonical_to_wide
from fusion_project.vertical_profiles import (
    bin_profiles_to_levels,
    build_vertical_validation_metrics,
    effective_sample_size,
    extract_observed_profiles,
    summarise_profile_coverage,
)


def _profile_rows(heights, values, variable="wind_speed", source="wind_profiler", time="2022-07-02 00:00"):
    return [
        dict(
            time_bjt=pd.Timestamp(time),
            source=source,
            site_id="53914",
            lat=35.6,
            lon=106.1,
            elev=2151.0,
            height_agl=float(h),
            variable=variable,
            value=float(v),
            unit="m s-1",
            qc_flag=0,
            qc_score=1.0,
            qc_reason="",
        )
        for h, v in zip(heights, values)
    ]


class SurfaceTableIsolationTest(unittest.TestCase):
    def test_profile_levels_no_longer_collapse_into_the_surface_table(self):
        """Regression: pivot_table averaged 150 m-10 km into one 'wind speed' feature."""
        rows = _profile_rows([150, 1000, 5000, 10000], [5.0, 12.0, 25.0, 40.0])
        rows += [
            dict(
                time_bjt=pd.Timestamp("2022-07-02 00:00"),
                source="obs_disaster",
                site_id="53914",
                lat=35.6,
                lon=106.1,
                elev=2151.0,
                height_agl=10.0,
                variable="wind_speed_10min_avg",
                value=3.0,
                unit="m s-1",
                qc_flag=0,
                qc_score=1.0,
                qc_reason="",
            )
        ]
        wide = canonical_to_wide(pd.DataFrame(rows))
        self.assertIn("obs_disaster_wind_speed_10min_avg", wide.columns)
        self.assertNotIn("wind_profiler_wind_speed", wide.columns)
        self.assertAlmostEqual(wide["obs_disaster_wind_speed_10min_avg"].iloc[0], 3.0)

    def test_profile_variables_are_excluded_even_near_the_surface(self):
        rows = _profile_rows([0, 10], [15.0, 14.8], variable="temperature_profile", source="microwave")
        self.assertTrue(canonical_to_wide(pd.DataFrame(rows)).empty)


class ExtractProfilesTest(unittest.TestCase):
    def test_only_levels_within_range_are_kept(self):
        rows = _profile_rows([150, 1000, 5000], [5.0, 12.0, 25.0])
        profiles = extract_observed_profiles(pd.DataFrame(rows), max_height_agl=3000.0)
        self.assertEqual(sorted(profiles["height_agl"]), [150.0, 1000.0])
        self.assertEqual(set(profiles["target_variable"]), {"wind_speed"})

    def test_rainy_time_steps_are_dropped(self):
        rows = _profile_rows([150, 500], [5.0, 6.0], variable="temperature_profile", source="microwave")
        rows.append(
            dict(
                time_bjt=pd.Timestamp("2022-07-02 00:00"),
                source="microwave",
                site_id="53914",
                lat=35.6,
                lon=106.1,
                elev=2151.0,
                height_agl=0.0,
                variable="rain_flag",
                value=1.0,
                unit="",
                qc_flag=0,
                qc_score=1.0,
                qc_reason="",
            )
        )
        self.assertTrue(extract_observed_profiles(pd.DataFrame(rows)).empty)
        self.assertEqual(len(extract_observed_profiles(pd.DataFrame(rows), drop_rainy=False)), 2)


class BinToLevelsTest(unittest.TestCase):
    def test_heights_snap_to_the_nearest_target_level(self):
        rows = _profile_rows([90, 260, 1020], [5.0, 6.0, 7.0])
        binned = bin_profiles_to_levels(extract_observed_profiles(pd.DataFrame(rows)))
        self.assertEqual(sorted(binned["level_m"]), [100.0, 250.0, 1000.0])

    def test_samples_far_from_every_level_are_dropped(self):
        rows = _profile_rows([1750], [9.0])
        binned = bin_profiles_to_levels(extract_observed_profiles(pd.DataFrame(rows)), tolerance_m=100.0)
        self.assertTrue(binned.empty)

    def test_coverage_summary_counts_levels(self):
        rows = _profile_rows([100, 250], [5.0, 6.0])
        coverage = summarise_profile_coverage(bin_profiles_to_levels(extract_observed_profiles(pd.DataFrame(rows))))
        self.assertEqual(len(coverage), 2)
        self.assertEqual(set(coverage["sample_count"]), {1})


class EffectiveSampleSizeTest(unittest.TestCase):
    def test_white_noise_keeps_almost_all_samples(self):
        rng = np.random.default_rng(0)
        n_eff = effective_sample_size(pd.Series(rng.normal(size=500)))
        self.assertGreater(n_eff, 300)

    def test_strongly_autocorrelated_series_is_heavily_discounted(self):
        ramp = pd.Series(np.linspace(0.0, 10.0, 500))
        self.assertLess(effective_sample_size(ramp), 20)


class VerticalMetricsTest(unittest.TestCase):
    def test_metrics_are_reported_per_level(self):
        times = pd.date_range("2022-07-02 00:00", periods=6, freq="6min")
        obs, mod = [], []
        for level, bias in [(100.0, 1.0), (500.0, 3.0)]:
            for t in times:
                obs.append(dict(time_bjt=t, site_id="53914", target_variable="wind_speed", level_m=level, value=5.0))
                mod.append(
                    dict(time_bjt=t, site_id="53914", target_variable="wind_speed", level_m=level, wrf_value=5.0 + bias)
                )
        metrics = build_vertical_validation_metrics(pd.DataFrame(obs), pd.DataFrame(mod))
        self.assertEqual(len(metrics), 2)
        by_level = metrics.set_index("level_m")
        self.assertAlmostEqual(by_level.loc[100.0, "wrf_bias"], 1.0)
        self.assertAlmostEqual(by_level.loc[500.0, "wrf_bias"], 3.0)
        self.assertIn("effective_sample_size", metrics.columns)

    def test_unmatched_times_are_not_paired(self):
        obs = pd.DataFrame(
            [dict(time_bjt=pd.Timestamp("2022-07-02 00:00"), site_id="53914",
                  target_variable="wind_speed", level_m=100.0, value=5.0)]
        )
        mod = pd.DataFrame(
            [dict(time_bjt=pd.Timestamp("2022-07-02 02:00"), site_id="53914",
                  target_variable="wind_speed", level_m=100.0, wrf_value=8.0)]
        )
        self.assertTrue(build_vertical_validation_metrics(obs, mod).empty)

    def test_no_fusion_columns_when_no_fused_profile_was_supplied(self):
        """Regression: fusion defaulted to the WRF column, so the CSV carried a
        fusion_rmse identical to wrf_rmse at every level -- a measurement that was never
        made, presented as a null result."""
        times = pd.date_range("2022-07-02 00:00", periods=6, freq="6min")
        obs = pd.DataFrame(
            [dict(time_bjt=t, site_id="53914", target_variable="wind_speed", level_m=100.0, value=5.0) for t in times]
        )
        mod = pd.DataFrame(
            [dict(time_bjt=t, site_id="53914", target_variable="wind_speed", level_m=100.0, wrf_value=6.0)
             for t in times]
        )
        metrics = build_vertical_validation_metrics(obs, mod)
        self.assertIn("wrf_rmse", metrics.columns)
        self.assertFalse([col for col in metrics.columns if col.startswith("fusion_")])

    def test_fusion_columns_appear_when_a_fused_profile_is_supplied(self):
        times = pd.date_range("2022-07-02 00:00", periods=6, freq="6min")
        obs = pd.DataFrame(
            [dict(time_bjt=t, site_id="53914", target_variable="wind_speed", level_m=100.0, value=5.0) for t in times]
        )
        mod = pd.DataFrame(
            [dict(time_bjt=t, site_id="53914", target_variable="wind_speed", level_m=100.0,
                  wrf_value=6.0, fusion_value=5.5) for t in times]
        )
        metrics = build_vertical_validation_metrics(obs, mod)
        self.assertAlmostEqual(metrics["wrf_rmse"].iloc[0], 1.0)
        self.assertAlmostEqual(metrics["fusion_rmse"].iloc[0], 0.5)




class CircularMetricsTest(unittest.TestCase):
    def test_wrap_around_difference_is_the_short_way(self):
        from fusion_project.vertical_profiles import angular_difference

        np.testing.assert_allclose(angular_difference([10.0], [350.0]), [20.0])
        np.testing.assert_allclose(angular_difference([350.0], [10.0]), [-20.0])

    def test_bias_across_the_zero_crossing_is_not_inflated(self):
        """Plain arithmetic would report a 340 degree bias for a 20 degree error."""
        from fusion_project.vertical_profiles import circular_metrics

        result = circular_metrics([350.0, 355.0, 5.0], [10.0, 15.0, 25.0], [10.0, 15.0, 25.0])
        self.assertAlmostEqual(result["wrf_bias"], 20.0)
        self.assertAlmostEqual(result["wrf_rmse"], 20.0)

    def test_wind_direction_is_scored_circularly_by_the_metric_builder(self):
        times = pd.date_range("2022-07-02 00:00", periods=4, freq="6min")
        obs = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="wind_direction", level_m=100.0, value=350.0)
            for t in times
        ])
        mod = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="wind_direction", level_m=100.0, wrf_value=10.0)
            for t in times
        ])
        metrics = build_vertical_validation_metrics(obs, mod)
        self.assertTrue(bool(metrics["is_circular"].iloc[0]))
        self.assertAlmostEqual(metrics["wrf_bias"].iloc[0], 20.0)

    def test_non_circular_variables_keep_ordinary_metrics(self):
        times = pd.date_range("2022-07-02 00:00", periods=4, freq="6min")
        obs = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="temperature", level_m=100.0, value=10.0)
            for t in times
        ])
        mod = pd.DataFrame([
            dict(time_bjt=t, site_id="53914", target_variable="temperature", level_m=100.0, wrf_value=12.0)
            for t in times
        ])
        metrics = build_vertical_validation_metrics(obs, mod)
        self.assertFalse(bool(metrics["is_circular"].iloc[0]))
        self.assertAlmostEqual(metrics["wrf_bias"].iloc[0], 2.0)


if __name__ == "__main__":
    unittest.main()
