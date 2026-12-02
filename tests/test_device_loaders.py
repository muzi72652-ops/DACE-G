import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fusion_project.device_loaders import (
    read_flux_file,
    read_microwave_profile_file,
    read_sonic_file,
)


STATIONS = {
    "53914": {"lat": 35.6003, "lon": 106.1442, "elev": 2153.0},
    "Y3228": {"lat": 35.6625, "lon": 106.1747, "elev": 2317.0},
    "Y3301": {"lat": 35.6844, "lon": 106.2311, "elev": 2380.0},
}


class DeviceLoaderTest(unittest.TestCase):
    def test_microwave_ascii_profile_returns_height_resolved_temperature(self):
        text = "\n".join(
            [
                "# TPC File",
                "2   # Number of Altitude Levels",
                "0, 10  # Altitude Levels",
                "# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , T(H1) [K] , T(H2) [K]",
                "22 , 07 , 31 , 00 , 01 , 00 , 0 , 291.9 , 291.7",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "220731.TPC.ASC"
            path.write_text(text, encoding="utf-8")

            frame = read_microwave_profile_file(path, site_id="53914", stations=STATIONS)

        profile = frame[frame["variable"] == "temperature_profile"].reset_index(drop=True)
        self.assertEqual(2, len(profile))
        self.assertEqual([0.0, 10.0], profile["height_agl"].tolist())
        self.assertAlmostEqual(18.75, profile.iloc[0]["value"], places=2)
        self.assertEqual(pd.Timestamp("2022-07-31 00:01:00"), profile.iloc[0]["time_bjt"])
        # The rain flag rides along for clear-sky screening.
        self.assertEqual(1, int((frame["variable"] == "rain_flag").sum()))

    def test_sonic_toa5_file_extracts_wind_and_temperature_variables(self):
        text = "\n".join(
            [
                '"TOA5","site","CR800","1","x","x","x","wind_30min"',
                '"TIMESTAMP","RECORD","wind_Magnitude_WVT","wind_Direction_WVT","wind_W_Avg","wind_T_Avg"',
                '"TS","RN","m/s","Deg","m/s","degreeC"',
                '"","","Smp","Smp","Avg","Avg"',
                '"2022-07-01 20:00:00",1,3.2,180.0,-0.2,18.5',
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wind_30min.dat"
            path.write_text(text, encoding="utf-8")

            frame = read_sonic_file(path, site_id="Y3228", stations=STATIONS)

        self.assertEqual(
            {"sonic_wind_speed", "sonic_wind_direction", "sonic_vertical_velocity", "sonic_temperature"},
            set(frame["variable"]),
        )
        self.assertEqual("sonic", frame.iloc[0]["source"])
        self.assertEqual(pd.Timestamp("2022-07-01 20:00:00"), frame.iloc[0]["time_bjt"])

    def test_flux_file_extracts_boundary_layer_features_and_converts_pressure(self):
        text = "\n".join(
            [
                '"TOA5","CR1000XSeries","CR1000X","1","x","x","x","flux"',
                '"TIMESTAMP","RECORD","LE_wpl","Hs","u_star","t_hmp_Avg","rh_hmp_Avg","press_Avg"',
                '"TS","RN","W/m^2","W/m^2","m/s","C","fraction","kPa"',
                '"","","Smp","Smp","Smp","Avg","Avg","Avg"',
                '"2022-07-01 20:00:00",1,25.0,80.0,0.5,18.0,0.72,76.5',
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "CR1000XSeries_flux.dat"
            path.write_text(text, encoding="utf-8")

            frame = read_flux_file(path, site_id="Y3301", stations=STATIONS)

        self.assertIn("sensible_heat_flux", set(frame["variable"]))
        self.assertIn("station_pressure", set(frame["variable"]))
        pressure = frame[frame["variable"] == "station_pressure"].iloc[0]
        self.assertAlmostEqual(765.0, pressure["value"])
        self.assertEqual("hPa", pressure["unit"])


if __name__ == "__main__":
    unittest.main()
