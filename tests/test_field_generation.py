import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fusion_project.field_generation import (
    generate_surface_field,
    generate_volume_0_3km_field,
    write_field_output_collection,
    write_field_outputs,
)


def toy_wrf_dataset():
    time = pd.date_range("2022-07-01 20:00:00", periods=1, freq="h")
    lat = np.array([[35.0, 35.0], [35.1, 35.1]])
    lon = np.array([[106.0, 106.1], [106.0, 106.1]])
    hgt = np.array([[2000.0, 2100.0], [2200.0, 2300.0]])
    dims2 = ("Time", "south_north", "west_east")
    dims3 = ("Time", "bottom_top", "south_north", "west_east")
    dims3s = ("Time", "bottom_top_stag", "south_north", "west_east")
    return xr.Dataset(
        {
            "T2": (dims2, np.full((1, 2, 2), 293.15)),
            "Q2": (dims2, np.full((1, 2, 2), 0.008)),
            "PSFC": (dims2, np.full((1, 2, 2), 80000.0)),
            "U10": (dims2, np.full((1, 2, 2), 3.0)),
            "V10": (dims2, np.full((1, 2, 2), 4.0)),
            "HGT": (dims2, hgt.reshape(1, 2, 2)),
            "XLAT": (dims2, lat.reshape(1, 2, 2)),
            "XLONG": (dims2, lon.reshape(1, 2, 2)),
            "T": (dims3, np.full((1, 3, 2, 2), 0.0)),
            "P": (dims3, np.full((1, 3, 2, 2), 1000.0)),
            "PB": (dims3, np.full((1, 3, 2, 2), 80000.0)),
            "QVAPOR": (dims3, np.full((1, 3, 2, 2), 0.006)),
            "PH": (dims3s, np.zeros((1, 4, 2, 2))),
            "PHB": (
                dims3s,
                np.broadcast_to(np.array([0.0, 1000.0, 3000.0, 6000.0]).reshape(1, 4, 1, 1) * 9.81, (1, 4, 2, 2)),
            ),
        },
        coords={"Time": time},
    )


class FieldGenerationTest(unittest.TestCase):
    def test_generate_surface_field_outputs_wrf_fusion_increment_and_uncertainty(self):
        ds = toy_wrf_dataset()
        comparisons = pd.DataFrame(
            {
                "time_bjt": [pd.Timestamp("2022-07-01 20:00:00")],
                "site_id": ["Y3227"],
                "target_variable": ["temperature"],
                "lat": [35.0],
                "lon": [106.0],
                "wrf_value": [20.0],
                "fusion_value": [22.0],
                "uncertainty": [0.5],
                "split": ["validation"],
            }
        )

        field = generate_surface_field(ds, comparisons, variables=["temperature"], radius_km=50)

        self.assertIn("temperature_wrf", field)
        self.assertIn("temperature_fusion", field)
        self.assertIn("temperature_increment", field)
        self.assertIn("temperature_uncertainty", field)
        self.assertEqual((1, 2, 2), field["temperature_fusion"].shape)
        self.assertGreater(float(field["temperature_increment"].isel(Time=0, south_north=0, west_east=0)), 0.0)

    def test_generate_volume_0_3km_field_uses_surface_increment_with_height_decay(self):
        ds = toy_wrf_dataset()
        surface = xr.Dataset(
            {
                "temperature_increment": (("Time", "south_north", "west_east"), np.full((1, 2, 2), 2.0)),
                "temperature_uncertainty": (("Time", "south_north", "west_east"), np.full((1, 2, 2), 0.5)),
            },
            coords={"Time": ds["Time"], "south_north": [0, 1], "west_east": [0, 1]},
        )

        volume = generate_volume_0_3km_field(ds, surface, variables=["temperature"], agl_levels_m=[0, 1000, 3000])

        self.assertIn("height_agl", volume.dims)
        self.assertIn("temperature_fusion", volume)
        low = float(volume["temperature_increment"].isel(Time=0, height_agl=0, south_north=0, west_east=0))
        high = float(volume["temperature_increment"].isel(Time=0, height_agl=2, south_north=0, west_east=0))
        self.assertGreater(low, high)

    def test_write_field_outputs_creates_netcdf_and_index(self):
        ds = toy_wrf_dataset()
        comparisons = pd.DataFrame()
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_field_outputs(
                ds,
                comparisons,
                output_dir=Path(tmp),
                variables=["temperature"],
                agl_levels_m=[0, 1000],
            )

            self.assertTrue(outputs["surface_index"].exists())
            self.assertTrue(outputs["surface_files"][0].exists())
            self.assertTrue(outputs["volume_files"][0].exists())

    def test_write_field_output_collection_creates_bounded_time_index(self):
        ds1 = toy_wrf_dataset()
        ds2 = toy_wrf_dataset().assign_coords(Time=pd.date_range("2022-07-01 21:00:00", periods=1, freq="h"))
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_field_output_collection(
                [ds1, ds2],
                pd.DataFrame(),
                output_dir=Path(tmp),
                variables=["temperature"],
                agl_levels_m=[0, 1000],
            )

            index = pd.read_csv(outputs["surface_index"], encoding="utf-8-sig")
            self.assertEqual(2, len(index))
            self.assertEqual(2, len(outputs["surface_files"]))
            self.assertEqual(2, len(outputs["volume_files"]))
            self.assertTrue(all(path.exists() for path in outputs["surface_files"]))


if __name__ == "__main__":
    unittest.main()
