import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fusion_project.inventory import DataAsset, InventoryScanner, summarize_inventory


class InventoryTest(unittest.TestCase):
    def test_inventory_scanner_records_source_path_size_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "A_20220701120000.txt"
            sample.write_text("hello", encoding="utf-8")

            scanner = InventoryScanner({"sample_source": root})
            assets = scanner.scan()

            self.assertEqual(1, len(assets))
            self.assertEqual("sample_source", assets[0].source)
            self.assertEqual(str(sample), assets[0].raw_path)
            self.assertEqual(5, assets[0].size_bytes)
            self.assertTrue(assets[0].content_hash.startswith("partial:"))

    def test_inventory_summary_ignores_missing_file_times(self):
        assets = [
            DataAsset("src", "a.txt", 1, None, "2026-01-01T00:00:00+08:00", "partial:a"),
            DataAsset("src", "b_20220701120000.txt", 1, "2022-07-01T12:00:00", "2026-01-01T00:00:00+08:00", "partial:b"),
        ]

        summary = summarize_inventory(assets)

        self.assertEqual("2022-07-01T12:00:00", summary.loc[0, "first_file_time"])
        self.assertEqual("2022-07-01T12:00:00", summary.loc[0, "last_file_time"])

if __name__ == "__main__":
    unittest.main()
