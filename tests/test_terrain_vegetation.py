import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from fusion_project.terrain_vegetation import (
    generate_terrain_vegetation_grid,
    generate_terrain_vegetation_station_features,
    write_terrain_vegetation_products,
)


def toy_land_surface_dataset():
    dims = ("Time", "south_north", "west_east")
    lat = np.array([[35.0, 35.0, 35.0], [35.1, 35.1, 35.1], [35.2, 35.2, 35.2]])
    lon = np.array([[106.0, 106.1, 106.2], [106.0, 106.1, 106.2], [106.0, 106.1, 106.2]])
    hgt = np.array([[2000.0, 2050.0, 2100.0], [2100.0, 2200.0, 2300.0], [2200.0, 2350.0, 2500.0]])
    veg = np.array([[20.0, 30.0, 40.0], [35.0, 50.0, 60.0], [45.0, 65.0, 80.0]])
    lu = np.array([[1, 1, 2], [2, 3, 3], [4, 4, 5]])
    return xr.Dataset(
        {
            "XLAT": (dims, lat.reshape(1, 3, 3)),
            "XLONG": (dims, lon.reshape(1, 3, 3)),
            "HGT": (dims, hgt.reshape(1, 3, 3)),
            "VEGFRA": (dims, veg.reshape(1, 3, 3)),
            "LU_INDEX": (dims, lu.reshape(1, 3, 3)),
        }
    )


class TerrainVegetationFeatureTest(unittest.TestCase):
    def test_generate_grid_adds_terrain_and_vegetation_features(self):
        grid = generate_terrain_vegetation_grid(toy_land_surface_dataset())

        for name in [
            "lat",
            "lon",
            "terrain_height",
            "slope_degree",
            "aspect_degree",
            "terrain_relief_m",
            "local_elevation_anomaly_m",
            "vegetation_fraction",
            "land_use_index",
        ]:
            self.assertIn(name, grid)
        self.assertEqual((3, 3), grid["slope_degree"].shape)
        self.assertGreater(float(grid["terrain_relief_m"].isel(south_north=1, west_east=1)), 0.0)
        self.assertGreaterEqual(float(grid["aspect_degree"].min()), 0.0)
        self.assertLessEqual(float(grid["aspect_degree"].max()), 360.0)

    def test_generate_station_features_matches_nearest_grid_cell(self):
        stations = {
            "A": {"lat": 35.01, "lon": 106.01, "elev": 1990.0, "role": "train"},
            "B": {"lat": 35.19, "lon": 106.19, "elev": 2510.0, "role": "validation"},
        }

        features = generate_terrain_vegetation_station_features(toy_land_surface_dataset(), stations)

        self.assertEqual(["A", "B"], features["site_id"].tolist())
        first = features[features["site_id"].eq("A")].iloc[0]
        self.assertEqual(2000.0, first["terrain_height"])
        self.assertEqual(20.0, first["vegetation_fraction"])
        self.assertIn("station_minus_grid_elev_m", features.columns)
        self.assertIn("grid_match_distance_km", features.columns)
        self.assertLess(first["grid_match_distance_km"], 2.0)

    def test_write_terrain_vegetation_products_creates_grid_and_station_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_terrain_vegetation_products(
                toy_land_surface_dataset(),
                stations={"A": {"lat": 35.0, "lon": 106.0, "elev": 2000.0}},
                output_dir=Path(tmp),
            )

            self.assertTrue(outputs["grid"].exists())
            self.assertTrue(outputs["station_features"].exists())


if __name__ == "__main__":
    unittest.main()
