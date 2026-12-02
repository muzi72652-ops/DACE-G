import unittest

import numpy as np
import pandas as pd
import xarray as xr

from fusion_project.vertical_profiles import (
    _destagger,
    _relative_humidity_from_mixing_ratio,
    extract_wrf_profiles,
)

SITES = {
    "inside": {"lat": 35.66, "lon": 106.20},
    "outside": {"lat": 35.10, "lon": 106.20},
    "no_coords": {"lat": None, "lon": None},
}


def _dataset(n_times=2, n_levels=6):
    lat = np.tile(np.linspace(35.55, 35.78, 5).reshape(-1, 1), (1, 5))
    lon = np.tile(np.linspace(106.06, 106.34, 5).reshape(1, -1), (5, 1))
    shape = (n_times, n_levels, 5, 5)
    # Geopotential heights: terrain 2000 m plus 200 m per level.
    z_stag = np.zeros((n_times, n_levels + 1, 5, 5))
    for k in range(n_levels + 1):
        z_stag[:, k] = 2000.0 + 200.0 * k
    theta = np.full(shape, 300.0) - np.arange(n_levels).reshape(1, -1, 1, 1) * 2.0
    pressure = np.full(shape, 80000.0) - np.arange(n_levels).reshape(1, -1, 1, 1) * 2000.0
    return xr.Dataset(
        {
            "XLAT": (("south_north", "west_east"), lat),
            "XLONG": (("south_north", "west_east"), lon),
            "HGT": (("south_north", "west_east"), np.full((5, 5), 2000.0)),
            "PH": (("Time", "bottom_top_stag", "south_north", "west_east"), z_stag * 9.81),
            "PHB": (("Time", "bottom_top_stag", "south_north", "west_east"), np.zeros_like(z_stag)),
            "T": (("Time", "bottom_top", "south_north", "west_east"), theta - 300.0),
            "P": (("Time", "bottom_top", "south_north", "west_east"), pressure),
            "PB": (("Time", "bottom_top", "south_north", "west_east"), np.zeros(shape)),
            "QVAPOR": (("Time", "bottom_top", "south_north", "west_east"), np.full(shape, 0.006)),
            "U": (("Time", "bottom_top", "south_north", "west_east_stag"), np.full((n_times, n_levels, 5, 6), 3.0)),
            "V": (("Time", "bottom_top", "south_north_stag", "west_east"), np.full((n_times, n_levels, 6, 5), 4.0)),
            "Times": (("Time",), np.array([b"2022-07-02_00:00:00", b"2022-07-02_00:06:00"][:n_times])),
        }
    )


class DestaggerTest(unittest.TestCase):
    def test_staggered_axis_is_averaged_to_mass_points(self):
        values = np.array([[0.0, 10.0, 20.0]])
        np.testing.assert_allclose(_destagger(values, axis=1), [[5.0, 15.0]])


class MixingRatioHumidityTest(unittest.TestCase):
    def test_saturated_air_gives_full_humidity(self):
        # At 20 degC and 1000 hPa, saturation mixing ratio is about 0.0147 kg/kg.
        rh = _relative_humidity_from_mixing_ratio(20.0, 1000.0, 0.0147)
        self.assertGreater(rh, 95.0)
        self.assertLessEqual(rh, 100.0)

    def test_result_is_clipped_to_a_physical_range(self):
        self.assertEqual(float(_relative_humidity_from_mixing_ratio(20.0, 1000.0, 1.0)), 100.0)
        self.assertGreaterEqual(float(_relative_humidity_from_mixing_ratio(20.0, 1000.0, 1e-12)), 0.0)


class ExtractWrfProfilesTest(unittest.TestCase):
    def test_only_in_domain_sites_are_extracted(self):
        frame = extract_wrf_profiles(_dataset(), SITES, levels_m=[100.0, 500.0])
        self.assertEqual(set(frame["site_id"]), {"inside"})

    def test_levels_and_variables_are_produced(self):
        frame = extract_wrf_profiles(_dataset(), {"inside": SITES["inside"]}, levels_m=[100.0, 500.0])
        self.assertEqual(sorted(frame["level_m"].unique()), [100.0, 500.0])
        self.assertTrue(
            {"wind_speed", "wind_direction", "temperature", "relative_humidity"}.issubset(set(frame["target_variable"]))
        )

    def test_wind_is_destaggered_before_the_speed_is_formed(self):
        frame = extract_wrf_profiles(_dataset(), {"inside": SITES["inside"]}, levels_m=[100.0])
        speed = frame[frame["target_variable"] == "wind_speed"]["wrf_value"]
        np.testing.assert_allclose(speed.to_numpy(), 5.0)  # hypot(3, 4)

    def test_wind_direction_uses_the_meteorological_convention(self):
        frame = extract_wrf_profiles(_dataset(), {"inside": SITES["inside"]}, levels_m=[100.0])
        direction = frame[frame["target_variable"] == "wind_direction"]["wrf_value"].iloc[0]
        # u=3, v=4 blows toward the north-east, so it comes from the south-west.
        self.assertAlmostEqual(direction, 216.87, places=1)

    def test_times_are_converted_from_utc_to_beijing(self):
        frame = extract_wrf_profiles(_dataset(), {"inside": SITES["inside"]}, levels_m=[100.0])
        self.assertEqual(frame["time_bjt"].min(), pd.Timestamp("2022-07-02 08:00:00"))

    def test_levels_above_the_column_are_dropped_rather_than_extrapolated(self):
        frame = extract_wrf_profiles(_dataset(n_levels=3), {"inside": SITES["inside"]}, levels_m=[100.0, 9000.0])
        self.assertEqual(sorted(frame["level_m"].unique()), [100.0])


if __name__ == "__main__":
    unittest.main()
