import unittest

import pandas as pd

from fusion_project.canonical import ensure_canonical_columns
from fusion_project.station_fusion import feature_columns
from fusion_project.features import build_station_residual_table, canonical_to_wide


class FeatureBuilderTest(unittest.TestCase):
    def test_build_station_residual_table_pairs_obs_and_wrf_by_time_site_variable(self):
        canonical = ensure_canonical_columns(
            pd.DataFrame(
                {
                    "time_bjt": [
                        pd.Timestamp("2022-07-01 20:00:00"),
                        pd.Timestamp("2022-07-01 20:00:00"),
                        pd.Timestamp("2022-07-01 20:00:00"),
                    ],
                    "source": ["obs_disaster", "wrf_les", "wrf_les"],
                    "site_id": ["53910", "53910", "53910"],
                    "elev": [2843.0, 2843.0, 2843.0],
                    "variable": ["temperature", "temperature", "station_pressure"],
                    "value": [18.0, 16.0, 720.0],
                    "unit": ["degC", "degC", "hPa"],
                    "qc_score": [0.8, 1.0, 1.0],
                }
            )
        )

        table = build_station_residual_table(canonical, "temperature")

        self.assertEqual(1, len(table))
        self.assertEqual(18.0, float(table.loc[0, "obs_value"]))
        self.assertEqual(16.0, float(table.loc[0, "wrf_value"]))
        self.assertEqual(2.0, float(table.loc[0, "residual"]))
        self.assertEqual(0.8, float(table.loc[0, "qc_weight"]))
        self.assertIn("wrf_les_station_pressure", table.columns)
        self.assertEqual(pd.Timestamp("2022-07-01 20:00:00"), table.loc[0, "time_bjt"])

    def test_build_station_residual_table_merges_station_feature_frame(self):
        canonical = ensure_canonical_columns(
            pd.DataFrame(
                {
                    "time_bjt": [pd.Timestamp("2022-07-01 20:00:00"), pd.Timestamp("2022-07-01 20:00:00")],
                    "source": ["obs_disaster", "wrf_les"],
                    "site_id": ["53910", "53910"],
                    "variable": ["temperature", "temperature"],
                    "value": [18.0, 16.0],
                    "qc_score": [1.0, 1.0],
                }
            )
        )
        station_features = pd.DataFrame(
            {
                "site_id": ["53910"],
                "terrain_height": [2792.0],
                "vegetation_fraction": [65.0],
                "wind_shear_0_1000m": [0.006],
                "site_name": ["六盘山站"],
            }
        )

        table = build_station_residual_table(canonical, "temperature", station_features=station_features)

        self.assertEqual(2792.0, table.loc[0, "terrain_height"])
        self.assertEqual(65.0, table.loc[0, "vegetation_fraction"])
        self.assertEqual(0.006, table.loc[0, "wind_shear_0_1000m"])
        self.assertNotIn("site_name", table.columns)

    def test_feature_columns_are_deployment_available_whitelist_only(self):
        """Issue 4 / W1: feature_columns() returns only predictors deployment-available
        under the paper's τ (new_grid / new_station) — computable at an unobserved grid
        cell. Same-station observations, single-station instruments, QC weight and
        station-grid pairing columns are excluded by source category. Station elevation
        (elev) and dynamic WRF boundary-layer terms (wind_shear_*) are ALSO excluded:
        the grid has no 'station elevation' (§三.2) and the BL terms are time-misaligned
        (§三.3), so neither is deployment-available for this paper."""
        table = pd.DataFrame(
            {
                # deployable: geographic + terrain + WRF grid quantities
                "lat": [35.0], "lon": [106.0],
                "terrain_height": [1990.0], "vegetation_fraction": [0.6],
                "wrf_les_relative_humidity": [55.0],
                # NOT deployable
                "elev": [2000.0],                              # station-measured elevation (§三.2)
                "wind_shear_0_1000m": [0.01],                  # dynamic BL, time-misaligned (§三.3)
                "qc_weight": [1.0],
                "obs_disaster_relative_humidity": [60.0],      # same-station other obs
                "wind_profiler_wind_speed": [6.0],             # profiler obs (one station)
                "microwave_rain_flag": [0.0],                  # radiometer obs
                "flux_sensible_heat_flux": [80.0],             # tower obs
                "station_minus_grid_elev_m": [10.0],           # station-grid pairing
                "south_north": [128.0], "grid_match_distance_km": [0.4],
                "obs_value": [20.0], "wrf_value": [18.0],
            }
        )

        cols = feature_columns(table)

        # deployable predictors are kept
        for keep in ["lat", "lon", "terrain_height", "vegetation_fraction",
                     "wrf_les_relative_humidity"]:
            self.assertIn(keep, cols)
        # leaks / non-deployable predictors are excluded
        for drop in ["elev", "wind_shear_0_1000m", "qc_weight",
                     "obs_disaster_relative_humidity", "wind_profiler_wind_speed",
                     "microwave_rain_flag", "flux_sensible_heat_flux", "station_minus_grid_elev_m",
                     "south_north", "grid_match_distance_km", "obs_value", "wrf_value"]:
            self.assertNotIn(drop, cols)


if __name__ == "__main__":
    unittest.main()


class TimeSnappingTest(unittest.TestCase):
    def _rows(self, obs_times, wrf_times):
        rows = []
        for t in obs_times:
            rows.append(dict(time_bjt=pd.Timestamp(t), source="obs_disaster", site_id="A",
                             lat=35.6, lon=106.2, elev=2000.0, height_agl=2.0,
                             variable="temperature", value=10.0, unit="degC",
                             qc_flag=0, qc_score=1.0, qc_reason=""))
        for t in wrf_times:
            rows.append(dict(time_bjt=pd.Timestamp(t), source="wrf_les", site_id="A",
                             lat=35.6, lon=106.2, elev=2000.0, height_agl=2.0,
                             variable="temperature", value=12.0, unit="degC",
                             qc_flag=0, qc_score=1.0, qc_reason=""))
        return pd.DataFrame(rows)

    def test_exact_join_loses_most_five_minute_observations(self):
        """5-minute observations meet 6-minute model output only twice an hour."""
        obs = ["2022-07-02 00:00", "2022-07-02 00:05", "2022-07-02 00:10", "2022-07-02 00:15"]
        wrf = ["2022-07-02 00:00", "2022-07-02 00:06", "2022-07-02 00:12", "2022-07-02 00:18"]
        table = build_station_residual_table(self._rows(obs, wrf), "temperature")
        self.assertEqual(len(table), 1)

    def test_snapping_recovers_the_discarded_pairs(self):
        obs = ["2022-07-02 00:00", "2022-07-02 00:05", "2022-07-02 00:10", "2022-07-02 00:15"]
        wrf = ["2022-07-02 00:00", "2022-07-02 00:06", "2022-07-02 00:12", "2022-07-02 00:18"]
        table = build_station_residual_table(self._rows(obs, wrf), "temperature", snap_minutes=6)
        self.assertGreaterEqual(len(table), 3)
        self.assertTrue((table["obs_value"] == 10.0).all())
        self.assertTrue((table["wrf_value"] == 12.0).all())

    def test_snapping_rounds_to_the_nearest_grid_time(self):
        wide = canonical_to_wide(self._rows(["2022-07-02 00:05"], ["2022-07-02 00:06"]), snap_minutes=6)
        self.assertEqual(wide["time_bjt"].iloc[0], pd.Timestamp("2022-07-02 00:06"))
