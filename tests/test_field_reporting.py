import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

from fusion_project.reporting import create_field_figures


class FieldReportingTest(unittest.TestCase):
    def test_create_field_figures_writes_map_and_vertical_pngs(self):
        lat = np.array([[35.0, 35.08], [35.04, 35.1]])
        lon = np.array([[106.0, 106.04], [106.1, 106.08]])
        surface = xr.Dataset(
            {
                "lat": (("south_north", "west_east"), lat),
                "lon": (("south_north", "west_east"), lon),
                "terrain_height": (("south_north", "west_east"), np.array([[2000.0, 2100.0], [2200.0, 2300.0]])),
                "temperature_wrf": (("Time", "south_north", "west_east"), np.full((1, 2, 2), 20.0)),
                "temperature_fusion": (("Time", "south_north", "west_east"), np.full((1, 2, 2), 21.0)),
                "temperature_increment": (("Time", "south_north", "west_east"), np.full((1, 2, 2), 1.0)),
                "temperature_uncertainty": (("Time", "south_north", "west_east"), np.full((1, 2, 2), 0.5)),
            },
            coords={"Time": ["2022-07-01T20:00:00"], "south_north": [0, 1], "west_east": [0, 1]},
        )
        volume = xr.Dataset(
            {
                "lat": surface["lat"],
                "lon": surface["lon"],
                "temperature_fusion": (("Time", "height_agl", "south_north", "west_east"), np.ones((1, 3, 2, 2))),
            },
            coords={"Time": surface["Time"], "height_agl": [0.0, 1000.0, 3000.0], "south_north": [0, 1], "west_east": [0, 1]},
        )
        stations = {
            "Y3227": {"lat": 35.02, "lon": 106.02, "role": "validation"},
            "53914": {"lat": 35.08, "lon": 106.08, "role": "train"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                outputs = create_field_figures(surface, volume, Path(tmp), variables=["temperature"], stations=stations)

            self.assertTrue(outputs["maps"][0].exists())
            self.assertGreater(outputs["maps"][0].stat().st_size, 0)
            self.assertTrue(outputs["vertical"][0].exists())
            self.assertGreater(outputs["vertical"][0].stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
