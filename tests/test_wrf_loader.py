import unittest

import numpy as np

from fusion_project.loaders import calculate_relative_humidity, nearest_grid_index


class WRFLoaderUtilitiesTest(unittest.TestCase):
    def test_nearest_grid_index_returns_closest_lat_lon_cell(self):
        lat = np.array([[35.0, 35.0], [36.0, 36.0]])
        lon = np.array([[106.0, 107.0], [106.0, 107.0]])

        self.assertEqual((1, 0), nearest_grid_index(lat, lon, 35.8, 106.1))

    def test_relative_humidity_is_bounded(self):
        rh = calculate_relative_humidity(
            temperature_c=np.array([20.0, -10.0]),
            pressure_hpa=np.array([850.0, 700.0]),
            specific_humidity=np.array([0.01, 1e-8]),
        )

        self.assertTrue(np.all(rh >= 0.0))
        self.assertTrue(np.all(rh <= 100.0))

    def test_relative_humidity_treats_q2_as_mixing_ratio(self):
        rh = calculate_relative_humidity(20.0, 1000.0, 0.0147)
        saturation = 6.112 * np.exp(17.67 * 20.0 / (20.0 + 243.5))
        expected = 100.0 * ((0.0147 * 1000.0) / (0.0147 + 0.622)) / saturation
        self.assertAlmostEqual(float(rh), float(expected), places=8)


if __name__ == "__main__":
    unittest.main()
