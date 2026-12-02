import unittest

import numpy as np
import xarray as xr

from fusion_project.loaders import WRFPointLoader, is_inside_domain, nearest_grid_index


def _grid():
    lat = np.linspace(35.5, 35.8, 10)
    lon = np.linspace(106.0, 106.4, 10)
    return np.meshgrid(lon, lat)[1], np.meshgrid(lon, lat)[0]


class DomainBoundsTest(unittest.TestCase):
    def test_point_inside_domain_is_accepted(self):
        lat, lon = _grid()
        self.assertTrue(is_inside_domain(lat, lon, 35.66, 106.2))

    def test_point_south_of_domain_is_rejected(self):
        """53916 sits ~6 km south of the d05 domain and must not be paired."""
        lat, lon = _grid()
        self.assertFalse(is_inside_domain(lat, lon, 35.49444, 106.30861))

    def test_missing_coordinates_are_rejected(self):
        lat, lon = _grid()
        self.assertFalse(is_inside_domain(lat, lon, None, None))
        self.assertFalse(is_inside_domain(lat, lon, np.nan, 106.2))

    def test_nearest_grid_index_clamps_outside_points(self):
        """Documents why is_inside_domain must be checked first."""
        lat, lon = _grid()
        sn, we = nearest_grid_index(lat, lon, 35.0, 106.2)
        self.assertEqual(sn, 0)  # silently snapped to the southern edge


class TruncatedOutputTest(unittest.TestCase):
    def _dataset(self, valid_steps: int, total_steps: int):
        t2 = np.zeros((total_steps, 4, 4), dtype=float)
        t2[:valid_steps] = 288.0
        return xr.Dataset({"T2": (("Time", "south_north", "west_east"), t2)})

    def test_all_valid_file_keeps_every_step(self):
        mask = WRFPointLoader.valid_time_mask(self._dataset(12, 12))
        self.assertEqual(int(mask.sum()), 12)

    def test_truncated_file_drops_zero_filled_steps(self):
        """wrfout_d05_2022-07-01_16 has only 5 of 12 steps written."""
        mask = WRFPointLoader.valid_time_mask(self._dataset(5, 12))
        self.assertEqual(int(mask.sum()), 5)
        self.assertTrue(mask[:5].all())
        self.assertFalse(mask[5:].any())

    def test_dataset_without_reference_variable_keeps_all_steps(self):
        ds = xr.Dataset({"HGT": (("south_north", "west_east"), np.ones((4, 4)))})
        ds = ds.expand_dims(Time=3)
        self.assertEqual(int(WRFPointLoader.valid_time_mask(ds).sum()), 3)


if __name__ == "__main__":
    unittest.main()
