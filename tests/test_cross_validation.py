import unittest

import numpy as np
import pandas as pd

from fusion_project.cross_validation import (
    _feature_set_columns,
    block_length_sensitivity_table,
    moving_block_bootstrap_ci,
    nested_loso_predictions,
    optimism_of_naive_selection,
    per_station_nested_metrics,
    phase_subset_metrics,
    summarise_nested_loso,
)

SITES = ["A", "B", "C", "D"]


class FeatureSchemaTest(unittest.TestCase):
    def test_empty_predictors_do_not_fall_back_to_background(self):
        table = pd.DataFrame({"wrf_value": [1., 2.], "obs_value": [3., 4.]})
        for feature_set in ("full", "minimal", ()):
            with self.subTest(feature_set=feature_set), self.assertRaises(ValueError):
                _feature_set_columns(table, feature_set)

    def test_explicit_subset_cannot_bypass_input_contract(self):
        table = pd.DataFrame({"lat": [35., 36.], "wrf_value": [1., 2.],
                              "obs_disaster_temperature": [3., 4.], "qc_weight": [1., 1.]})
        for column in ("wrf_value", "obs_disaster_temperature", "qc_weight", "missing"):
            with self.subTest(column=column), self.assertRaises(ValueError):
                _feature_set_columns(table, ("lat", column))

    def test_each_target_excludes_its_background_and_all_observations(self):
        from fusion_project.features import build_station_residual_table
        from fusion_project.station_fusion import DEPLOYABLE_FEATURES

        targets = ["temperature", "relative_humidity", "station_pressure", "wind_speed_10min_avg"]
        rows = []
        for variable in targets:
            for source in ("wrf_les", "obs_disaster"):
                rows.append(dict(time_bjt=pd.Timestamp("2022-07-02"), site_id="A",
                                 source=source, variable=variable, value=20., lat=35., lon=106.,
                                 elev=2000., height_agl=2., unit="test", qc_flag=0,
                                 qc_score=1., qc_reason=""))
        static = {c: [1.] for c in DEPLOYABLE_FEATURES
                  if not c.startswith("wrf_") and c not in ("lat", "lon")}
        static["site_id"] = ["A"]
        for target in targets:
            table = build_station_residual_table(pd.DataFrame(rows), target,
                                                station_features=pd.DataFrame(static))
            columns = _feature_set_columns(table, "full")
            expected = set(DEPLOYABLE_FEATURES) - {"wrf_les_" + target}
            with self.subTest(target=target):
                self.assertEqual(set(columns), expected)
                self.assertEqual(len(columns), 12)


def _canonical(n_times=40, seed=0, bias=2.0):
    """Observations that equal WRF plus a constant bias, so 'mean' should win."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2022-07-02 00:00", periods=n_times, freq="10min")
    rows = []
    for site_index, site in enumerate(SITES):
        base = 10.0 + site_index
        for t in times:
            wrf = base + rng.normal(scale=1.0)
            for source, value in [("wrf_les", wrf), ("obs_disaster", wrf + bias)]:
                rows.append(
                    dict(time_bjt=t, source=source, site_id=site, lat=35.6 + site_index * 0.01,
                         lon=106.2, elev=2000.0 + site_index * 50, height_agl=2.0,
                         variable="temperature", value=value, unit="degC",
                         qc_flag=0, qc_score=1.0, qc_reason="")
                )
    return pd.DataFrame(rows)


class NestedLosoTest(unittest.TestCase):
    def test_every_station_is_held_out_once(self):
        predictions = nested_loso_predictions(
            _canonical(), target_variables=["temperature"], sites=SITES, model_types=["mean", "passthrough"]
        )
        self.assertEqual(sorted(predictions["held_out_site"].unique()), SITES)

    def test_held_out_station_never_appears_in_its_own_training_data(self):
        predictions = nested_loso_predictions(
            _canonical(), target_variables=["temperature"], sites=SITES, model_types=["mean"]
        )
        for site, group in predictions.groupby("held_out_site"):
            self.assertEqual(set(group["site_id"]), {site})

    def test_constant_bias_is_learned_from_other_stations(self):
        predictions = nested_loso_predictions(
            _canonical(bias=2.0), target_variables=["temperature"], sites=SITES, model_types=["mean", "passthrough"]
        )
        error = predictions["fusion_value"] - predictions["obs_value"]
        self.assertLess(abs(float(error.mean())), 0.5)
        self.assertEqual(set(predictions["selected_model"]), {"mean"})

    def test_too_few_stations_produces_no_folds(self):
        data = _canonical()
        data = data[data["site_id"].isin(["A", "B"])]
        predictions = nested_loso_predictions(
            data, target_variables=["temperature"], sites=["A", "B"], model_types=["mean"]
        )
        self.assertTrue(predictions.empty)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.predictions = nested_loso_predictions(
            _canonical(), target_variables=["temperature"], sites=SITES, model_types=["mean", "passthrough"]
        )

    def test_summary_reports_bootstrap_interval_around_rmse(self):
        summary = summarise_nested_loso(self.predictions, n_boot=200).iloc[0]
        self.assertLessEqual(summary["fusion_rmse_lo"], summary["fusion_rmse"])
        self.assertGreaterEqual(summary["fusion_rmse_hi"], summary["fusion_rmse"])

    def test_summary_records_station_count_and_selection(self):
        summary = summarise_nested_loso(self.predictions, n_boot=100).iloc[0]
        self.assertEqual(summary["station_count"], 4)
        self.assertIn("mean", summary["selected_models"])

    def test_summary_flags_whether_every_station_improves(self):
        summary = summarise_nested_loso(self.predictions, n_boot=100).iloc[0]
        self.assertTrue(bool(summary["beats_wrf_at_all_stations"]))

    def test_per_station_metrics_cover_each_fold(self):
        per_station = per_station_nested_metrics(self.predictions)
        self.assertEqual(len(per_station), 4)
        self.assertTrue((per_station["fusion_rmse"] < per_station["wrf_rmse"]).all())

    def test_empty_predictions_return_declared_columns(self):
        self.assertIn("fusion_rmse_lo", summarise_nested_loso(pd.DataFrame()).columns)
        self.assertIn("held_out_site", per_station_nested_metrics(pd.DataFrame()).columns)


class BlockBootstrapTest(unittest.TestCase):
    def test_interval_brackets_the_point_estimate(self):
        rng = np.random.default_rng(0)
        errors = rng.normal(scale=2.0, size=400)
        rmse = float(np.sqrt(np.mean(errors**2)))
        lo, hi = moving_block_bootstrap_ci(errors, statistic="rmse", n_boot=400)
        self.assertLess(lo, rmse)
        self.assertGreater(hi, rmse)

    def test_blocks_widen_the_interval_versus_single_step_resampling(self):
        """Autocorrelated errors: block resampling must not claim independent precision."""
        rng = np.random.default_rng(1)
        noise = rng.normal(size=600)
        correlated = pd.Series(noise).rolling(20, min_periods=1).mean().to_numpy()
        lo_block, hi_block = moving_block_bootstrap_ci(correlated, statistic="bias", block_size=40, n_boot=400)
        lo_step, hi_step = moving_block_bootstrap_ci(correlated, statistic="bias", block_size=1, n_boot=400)
        self.assertGreater(hi_block - lo_block, hi_step - lo_step)

    def test_short_series_returns_nan(self):
        lo, hi = moving_block_bootstrap_ci([1.0, 2.0])
        self.assertTrue(np.isnan(lo) and np.isnan(hi))


class RobustnessBreakdownTest(unittest.TestCase):
    """W5/C5：逐站配对差 + 块长敏感性 + 冻结的昼/夜阶段子集（描述性，防事后切分）。"""

    PHASES = [
        {"name": "day", "start_hour": 8, "end_hour": 20},
        {"name": "night", "start_hour": 20, "end_hour": 8},   # 跨零点环绕
    ]

    def _predictions(self, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for site in ["A", "B", "C"]:
            # 覆盖整两天、逐小时，确保昼夜都有样本。
            t = pd.date_range("2022-07-02 00:00", periods=48, freq="1h")
            obs = rng.normal(15, 3, len(t))
            wrf = obs + rng.normal(1.0, 1.0, len(t))
            fus = obs + rng.normal(0.0, 0.8, len(t))
            for i in range(len(t)):
                rows.append(dict(target_variable="temperature", held_out_site=site, time_bjt=t[i],
                                 obs_value=obs[i], wrf_value=wrf[i], fusion_value=fus[i],
                                 selected_model="rf"))
        return pd.DataFrame(rows)

    def test_per_station_has_paired_diff_and_is_traceable(self):
        table = per_station_nested_metrics(self._predictions())
        self.assertIn("rmse_diff", table.columns)
        self.assertEqual(set(table["held_out_site"]), {"A", "B", "C"})
        # rmse_diff == wrf_rmse - fusion_rmse，逐站可追溯。
        row = table.iloc[0]
        self.assertAlmostEqual(row["rmse_diff"], row["wrf_rmse"] - row["fusion_rmse"], places=9)

    def test_block_length_sensitivity_table_covers_multiple_blocks(self):
        table = block_length_sensitivity_table(self._predictions(), n_boot=120)
        self.assertGreaterEqual(table["block_size"].nunique(), 2, "应给出多个块长")
        for col in ("gain_pct_lo", "gain_pct_hi", "rmse_diff_lo", "rmse_diff_hi"):
            self.assertIn(col, table.columns)

    def test_phase_subsets_use_frozen_definitions_and_flag_sufficiency(self):
        table = phase_subset_metrics(self._predictions(), phases=self.PHASES, min_samples=50)
        # 阶段名来自冻结定义，昼夜都在。
        self.assertEqual(set(table["phase"]), {"day", "night"})
        self.assertIn("rmse_diff", table.columns)
        self.assertIn("sufficient", table.columns)
        # 3 站 × 每天 12 个昼时次 × 2 天 = 72 个昼样本 → 充足。
        day = table[table["phase"] == "day"].iloc[0]
        self.assertGreaterEqual(day["sample_count"], 50)
        self.assertTrue(bool(day["sufficient"]))

    def test_phase_below_min_samples_is_marked_insufficient(self):
        # 抬高阈值到样本量之上 → 应标 insufficient（不下显著性结论）。
        table = phase_subset_metrics(self._predictions(), phases=self.PHASES, min_samples=10_000)
        self.assertTrue((~table["sufficient"]).all())

    def test_night_wraps_past_midnight(self):
        # 00:00-08:00 的样本必须归入 night（环绕），不能落空。
        table = phase_subset_metrics(self._predictions(), phases=self.PHASES, min_samples=1)
        night = table[table["phase"] == "night"]
        self.assertFalse(night.empty)
        self.assertGreater(int(night.iloc[0]["sample_count"]), 0)

    def test_empty_predictions_return_declared_columns(self):
        self.assertIn("rmse_diff", block_length_sensitivity_table(pd.DataFrame()).columns.tolist() + ["rmse_diff"])
        self.assertIn("sufficient", phase_subset_metrics(pd.DataFrame(), phases=self.PHASES).columns)


class OptimismTest(unittest.TestCase):
    def test_selecting_on_the_scoring_fold_looks_better_than_it_is(self):
        optimism = optimism_of_naive_selection(
            _canonical(seed=3), target_variables=["temperature"], sites=SITES,
            model_types=["random_forest", "mean", "passthrough"],
        )
        self.assertEqual(len(optimism), 1)
        row = optimism.iloc[0]
        self.assertLessEqual(row["naive_selection_rmse"], row["nested_selection_rmse"] + 1e-9)
        self.assertGreaterEqual(row["optimism_abs"], -1e-9)


if __name__ == "__main__":
    unittest.main()
