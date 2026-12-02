import tempfile
import unittest
from pathlib import Path

from fusion_project.device_loaders import (
    _rpg_header_unit,
    read_microwave_profile_file,
    rpg_product_of,
)

STATIONS = {"53914": {"lat": 35.60028, "lon": 106.14417, "elev": 2151.0}}

TPC_FILE = """# TPC File
1   # File Code
2   # Number of Samples
3   # Number of Altitude Levels
0, 100, 200  # Altitude Levels
# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , T(H1) [K] , T(H2) [K] , ... , T(Hn) [K] , Elev [DEG]
22 , 07 , 02 , 00 , 00 , 29 , 0 , 288.15 , 287.15 , 286.15 ,  89.91
22 , 07 , 02 , 00 , 01 , 29 , 1 , 289.15 , 288.15 , 287.15 ,  89.91
"""

# HPC stores absolute humidity and relative humidity as two blocks sharing one
# altitude-level line; only the header unit distinguishes them.
HPC_FILE = """# HPC File
1   # File Code
1   # Number of Samples
3   # Number of Altitude Levels
0, 100, 200  # Altitude Levels
# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , H(H1) [g/m^3] , H(H2) [g/m^3] , ... , H(Hn) [g/m^3] , Elev [DEG]
22 , 07 , 02 , 00 , 00 , 29 , 0 , 11.30 , 10.20 , 9.10 ,  89.91
# Ye , Mo , Da , Ho , Mi , Se , Rain Flag , H(H1) , H(H2) , ... , H(Hn)
22 , 07 , 02 , 00 , 00 , 29 , 0 , 95.1 , 90.2 , 85.3 ,  89.91
"""


def _write(tmpdir: str, name: str, content: str) -> Path:
    path = Path(tmpdir) / name
    path.write_text(content, encoding="utf-8")
    return path


class RpgProductTest(unittest.TestCase):
    def test_product_is_read_from_the_filename(self):
        self.assertEqual(rpg_product_of(Path("220702.TPC.ASC")), "TPC")
        self.assertEqual(rpg_product_of(Path("220702.HPC.ASC")), "HPC")

    def test_composite_temperature_is_a_distinct_product(self):
        # CMP.TPC and TPC are different retrievals of the same quantity at the same
        # times; collapsing them to one code would let both load and be averaged.
        self.assertEqual(rpg_product_of(Path("220702.CMP.TPC.ASC")), "CMP.TPC")

    def test_non_profile_products_are_ignored(self):
        self.assertIsNone(rpg_product_of(Path("220702.BRT.ASC")))
        self.assertIsNone(rpg_product_of(Path("220702.MET.ASC")))

    def test_header_unit_extraction(self):
        self.assertEqual(_rpg_header_unit("# Ye , Se , Rain Flag , T(H1) [K] , Elev [DEG]"), "K")
        self.assertEqual(_rpg_header_unit("# Ye , Se , Rain Flag , H(H1) [g/m^3] , Elev [DEG]"), "G/M^3")
        self.assertEqual(_rpg_header_unit("# Ye , Se , Rain Flag , H(H1) , H(H2)"), "")


class MicrowaveProfileTest(unittest.TestCase):
    def test_temperature_profile_is_converted_to_celsius(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "220702.TPC.ASC", TPC_FILE)
            frame = read_microwave_profile_file(path, site_id="53914", stations=STATIONS)
        profile = frame[frame["variable"] == "temperature_profile"]
        self.assertEqual(len(profile), 6)
        self.assertAlmostEqual(profile["value"].max(), 16.0, places=2)
        self.assertEqual(set(profile["unit"]), {"degC"})
        self.assertAlmostEqual(profile["lat"].iloc[0], 35.60028)

    def test_rain_flag_is_kept_for_clear_sky_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "220702.TPC.ASC", TPC_FILE)
            frame = read_microwave_profile_file(path, site_id="53914", stations=STATIONS)
        flags = frame[frame["variable"] == "rain_flag"]
        self.assertEqual(sorted(flags["value"].tolist()), [0.0, 1.0])

    def test_humidity_file_yields_both_absolute_and_relative_blocks(self):
        """Regression: both blocks were previously ingested as absolute humidity."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "220702.HPC.ASC", HPC_FILE)
            frame = read_microwave_profile_file(path, site_id="53914", stations=STATIONS)
        absolute = frame[frame["variable"] == "absolute_humidity_profile"]
        relative = frame[frame["variable"] == "relative_humidity_profile"]
        self.assertEqual(len(absolute), 3)
        self.assertEqual(len(relative), 3)
        self.assertEqual(set(absolute["unit"]), {"g m-3"})
        self.assertEqual(set(relative["unit"]), {"%"})
        self.assertAlmostEqual(absolute["value"].max(), 11.30)
        self.assertAlmostEqual(relative["value"].max(), 95.1)

    def test_rain_flag_is_not_duplicated_across_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "220702.HPC.ASC", HPC_FILE)
            frame = read_microwave_profile_file(path, site_id="53914", stations=STATIONS)
        self.assertEqual(int((frame["variable"] == "rain_flag").sum()), 1)


if __name__ == "__main__":
    unittest.main()
