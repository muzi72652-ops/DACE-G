import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from fusion_project.loaders import filter_files_by_date, path_date


class PathDateTest(unittest.TestCase):
    def test_wind_profiler_day_directory(self):
        path = Path("data/风廓线雷达/隆德/20220702/WNDOBS/ROBS/Z_RADA_I_53914_20220702000000.TXT")
        self.assertEqual(path_date(path), pd.Timestamp("2022-07-02"))

    def test_radiometer_two_digit_year_filename(self):
        self.assertEqual(path_date(Path("微波辐射计/隆德/M07/D02/220702.TPC.ASC")), pd.Timestamp("2022-07-02"))

    def test_undated_path_returns_none(self):
        self.assertIsNone(path_date(Path("通量观测/CR1000XSeries_flux.dat")))


class FilterFilesByDateTest(unittest.TestCase):
    def setUp(self):
        self.files = [Path(f"radar/隆德/2022070{day}/WNDOBS/ROBS/x.TXT") for day in range(1, 5)]

    def test_files_before_the_window_are_dropped(self):
        """Regression: max_files took the alphabetically first files, always day one,
        so a run windowed on a later day silently loaded nothing."""
        kept = filter_files_by_date(self.files, "2022-07-02 00:00", "2022-07-03 23:54")
        self.assertEqual([f.parts[2] for f in kept], ["20220702", "20220703"])

    def test_no_window_keeps_everything(self):
        self.assertEqual(filter_files_by_date(self.files), self.files)

    def test_undated_files_are_kept(self):
        undated = [Path("flux/CR1000XSeries_flux.dat")]
        self.assertEqual(filter_files_by_date(undated, "2022-07-02", "2022-07-03"), undated)

    def test_filtering_runs_before_any_max_files_cap(self):
        kept = filter_files_by_date(self.files, "2022-07-02", "2022-07-04")[:2]
        self.assertEqual([f.parts[2] for f in kept], ["20220702", "20220703"])


class MicrowaveCandidateSelectionTest(unittest.TestCase):
    """The radiometer archive is one directory per day for a whole month.

    Regression: ``_candidate_files`` returned all 31 days sorted, so a ``max_files`` cap
    kept only D01 -- outside every configured window -- and the 0-3 km temperature and
    humidity validation came out empty without any error.
    """

    def setUp(self):
        import tempfile

        from fusion_project.device_loaders import MicrowaveRadiometerLoader

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        for day in range(1, 6):
            day_dir = root / "隆德" / "M07" / f"D0{day}"
            day_dir.mkdir(parents=True)
            for product in ("CMP.TPC", "HPC", "LPR", "BRT"):
                (day_dir / f"22070{day}.{product}.ASC").write_text("", encoding="utf-8")

        config = SimpleNamespace(
            root=root,
            sources={"microwave": {"path": ".", "sites": {"隆德": "53914"}}},
            time_range={"start_bjt": "2022-07-02 00:00", "end_bjt": "2022-07-03 23:54"},
            site_registry={},
        )
        self.loader = MicrowaveRadiometerLoader(config)

    def test_only_in_window_profile_products_are_selected(self):
        names = sorted(path.name for path, _ in self.loader._candidate_files())
        self.assertEqual(
            names,
            ["220702.CMP.TPC.ASC", "220702.HPC.ASC", "220703.CMP.TPC.ASC", "220703.HPC.ASC"],
        )

    def test_liquid_water_and_brightness_temperature_are_not_loaded(self):
        names = [path.name for path, _ in self.loader._candidate_files()]
        self.assertFalse([name for name in names if ".LPR." in name or ".BRT." in name])

    def test_plain_tpc_is_excluded_when_the_composite_is_requested(self):
        day_dir = Path(self.tmp.name) / "隆德" / "M07" / "D02"
        (day_dir / "220702.TPC.ASC").write_text("", encoding="utf-8")
        names = [path.name for path, _ in self.loader._candidate_files()]
        self.assertNotIn("220702.TPC.ASC", names)
        self.assertIn("220702.CMP.TPC.ASC", names)


if __name__ == "__main__":
    unittest.main()
