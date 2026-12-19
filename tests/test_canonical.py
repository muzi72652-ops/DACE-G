import unittest

import pandas as pd

from fusion_project.canonical import (
    CANONICAL_COLUMNS,
    QC_UNCHECKED,
    ensure_canonical_columns,
    localize_to_beijing,
)


class CanonicalSchemaTest(unittest.TestCase):
    def test_ensure_canonical_columns_fills_defaults_and_orders_columns(self):
        df = pd.DataFrame(
            {
                "time_bjt": [pd.Timestamp("2022-07-01 20:00:00")],
                "source": ["obs_disaster"],
                "site_id": ["53910"],
                "variable": ["temperature"],
                "value": [20.5],
                "unit": ["degC"],
                "raw_path": ["raw.xls"],
            }
        )

        canonical = ensure_canonical_columns(df)

        self.assertEqual(CANONICAL_COLUMNS, list(canonical.columns))
        self.assertEqual(QC_UNCHECKED, int(canonical.loc[0, "qc_flag"]))
        self.assertEqual(1.0, float(canonical.loc[0, "qc_score"]))
        self.assertEqual("raw.xls", canonical.loc[0, "raw_path"])

    def test_source_time_to_beijing_keeps_china_local_time(self):
        bjt = localize_to_beijing(pd.Series(["2022-07-01 20:00:00"]), "Asia/Shanghai")

        self.assertEqual(pd.Timestamp("2022-07-01 20:00:00"), bjt.iloc[0])

    def test_source_time_to_beijing_converts_wrf_utc_time(self):
        bjt = localize_to_beijing(pd.Series(["2022-07-01 12:00:00"]), "UTC")

        self.assertEqual(pd.Timestamp("2022-07-01 20:00:00"), bjt.iloc[0])


if __name__ == "__main__":
    unittest.main()
