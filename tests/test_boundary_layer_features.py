import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from fusion_project.boundary_layer_features import (
    generate_boundary_layer_grid,
    generate_boundary_layer_station_features,
    write_boundary_layer_products,
)


def toy_boundary_layer_dataset():
    dims2 = ("Time", "south_north", "west_east")
    dims3 = ("Time", "bottom_top", "south_north", "west_east")
    dims3s = ("Time", "bottom_top_stag", "south_north", "west_east")
    lat = np.array([[35.0, 35.0], [35.1, 35.1]])
    lon = np.array([[106.0, 106.1], [106.0, 106.1]])
    hgt = np.full((2, 2), 2000.0)
    u = np.array([[[[2.0, 2.0], [2.0, 2.0]], [[5.0, 5.0], [5.0, 5.0]], [[12.0, 12.0], [12.0, 12.0]]]])
    v = np.array([[[[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]]])
    heights = np.array([0.0, 200.0, 1000.0, 2500.0])
    return xr.Dataset(
        {
            "XLAT": (dims2, lat.reshape(1, 2, 2)),
            "XLONG": (dims2, lon.reshape(1, 2, 2)),
            "HGT": (dims2, hgt.reshape(1, 2, 2)),
            "U": (dims3, u),
            "V": (dims3, v),
            "W": (dims3s, np.full((1, 4, 2, 2), 0.4)),
            "PH": (dims3s, np.zeros((1, 4, 2, 2))),
            "PHB": (dims3s, (hgt.reshape(1, 1, 2, 2) + heights.reshape(1, 4, 1, 1)) * 9.81),
            "PBLH": (dims2, np.full((1, 2, 2), 650.0)),
            "HFX": (dims2, np.full((1, 2, 2), 120.0)),
            "LH": (dims2, np.full((1, 2, 2), 80.0)),
            "UST": (dims2, np.full((1, 2, 2), 0.6)),
            "QFX": (dims2, np.full((1, 2, 2), 0.001)),
        }
    )


class BoundaryLayerFeatureTest(unittest.TestCase):
    def test_generate_grid_adds_low_level_shear_and_convection_features(self):
        grid = generate_boundary_layer_grid(toy_boundary_layer_dataset(), target_levels_m=[0, 200, 1000])

        for name in [
            "wind_speed_0m",
            "wind_speed_200m",
            "wind_speed_1000m",
            "wind_shear_0_200m",
            "wind_shear_0_1000m",
            "vertical_velocity_0_1000m_mean",
            "pblh",
            "sensible_heat_flux",
            "latent_heat_flux",
            "friction_velocity",
            "moisture_flux",
        ]:
            self.assertIn(name, grid)
        self.assertGreater(float(grid["wind_shear_0_1000m"].isel(Time=0, south_north=0, west_east=0)), 0.0)

    def test_generate_station_features_matches_nearest_grid_cell(self):
        stations = {"A": {"lat": 35.0, "lon": 106.0, "elev": 2000.0, "role": "train"}}

        features = generate_boundary_layer_station_features(toy_boundary_layer_dataset(), stations, target_levels_m=[0, 200, 1000])

        self.assertEqual(["A"], features["site_id"].tolist())
        self.assertIn("wind_shear_0_1000m", features.columns)
        self.assertIn("vertical_velocity_0_1000m_mean", features.columns)
        self.assertEqual(650.0, features.iloc[0]["pblh"])

    def test_write_boundary_layer_products_creates_grid_and_station_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_boundary_layer_products(
                toy_boundary_layer_dataset(),
                stations={"A": {"lat": 35.0, "lon": 106.0, "elev": 2000.0}},
                output_dir=Path(tmp),
                target_levels_m=[0, 200, 1000],
            )

            self.assertTrue(outputs["grid"].exists())
            self.assertTrue(outputs["station_features"].exists())


if __name__ == "__main__":
    unittest.main()
