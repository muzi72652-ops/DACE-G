import unittest

import pandas as pd

from fusion_project.canonical import QC_ERROR, QC_GOOD, QC_SUSPECT, ensure_canonical_columns
from fusion_project.qc import QualityController


class QualityControllerTest(unittest.TestCase):
    def test_physical_range_flags_error_without_overwriting_value(self):
        data = ensure_canonical_columns(
            pd.DataFrame(
                {
                    "time_bjt": [pd.Timestamp("2022-07-01 20:00:00")],
                    "source": ["obs"],
                    "site_id": ["A"],
                    "variable": ["relative_humidity"],
                    "value": [130.0],
                    "unit": ["%"],
                    "raw_path": ["a.xls"],
                }
            )
        )

        checked = QualityController.default().apply(data)

        self.assertEqual(QC_ERROR, int(checked.loc[0, "qc_flag"]))
        self.assertEqual(130.0, float(checked.loc[0, "value"]))
        self.assertIn("physical_range", checked.loc[0, "qc_reason"])

    def test_temporal_spike_flags_suspect_after_range_check(self):
        data = ensure_canonical_columns(
            pd.DataFrame(
                {
                    "time_bjt": pd.to_datetime(
                        [
                            "2022-07-01T12:00:00Z",
                            "2022-07-01T12:30:00Z",
                            "2022-07-01T13:00:00Z",
                        ]
                    ),
                    "source": ["obs", "obs", "obs"],
                    "site_id": ["A", "A", "A"],
                    "variable": ["temperature", "temperature", "temperature"],
                    "value": [20.0, 42.0, 21.0],
                    "unit": ["degC", "degC", "degC"],
                    "raw_path": ["a.xls", "a.xls", "a.xls"],
                }
            )
        )

        checked = QualityController.default().apply(data)

        self.assertEqual(QC_GOOD, int(checked.loc[0, "qc_flag"]))
        self.assertEqual(QC_SUSPECT, int(checked.loc[1, "qc_flag"]))
        self.assertIn("temporal_spike", checked.loc[1, "qc_reason"])


if __name__ == "__main__":
    unittest.main()
