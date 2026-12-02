import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fusion_project.results_catalog import CATALOG_COLUMNS, query_results_catalog, write_results_catalog


class ResultsCatalogTest(unittest.TestCase):
    def test_write_results_catalog_indexes_core_outputs_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paper = root / "outputs" / "paper"
            figures = paper / "figures" / "maps"
            fields = paper / "fields"
            models = paper / "models"
            figures.mkdir(parents=True)
            fields.mkdir(parents=True)
            models.mkdir(parents=True)

            pd.DataFrame({"target_variable": ["temperature"], "fusion_rmse": [1.0]}).to_csv(
                paper / "station_fusion_metrics.csv", index=False
            )
            pd.DataFrame({"fold_type": ["time_block"], "target_variable": ["temperature"]}).to_csv(
                paper / "stability_validation_metrics.csv", index=False
            )
            pd.DataFrame({"time_bjt": ["2022-07-01 20:00:00"], "surface_file": [str(fields / "surface_field_202207012000.nc")]}).to_csv(
                fields / "surface_field_index.csv", index=False
            )
            (fields / "surface_field_202207012000.nc").write_text("netcdf-placeholder", encoding="utf-8")
            pd.DataFrame(
                {
                    "target_variable": ["temperature"],
                    "model_file": [str(models / "station_residual_model_temperature.pkl")],
                    "metadata_file": [str(models / "station_residual_model_temperature.json")],
                }
            ).to_csv(models / "trained_model_manifest.csv", index=False)
            (models / "station_residual_model_temperature.pkl").write_bytes(b"model")
            (models / "station_residual_model_temperature.json").write_text("{}", encoding="utf-8")
            (figures / "map_temperature_quad.png").write_bytes(b"png")

            outputs = write_results_catalog(paper, root=root)
            catalog = pd.read_csv(outputs["csv"], encoding="utf-8-sig")
            payload = json.loads(outputs["json"].read_text(encoding="utf-8"))

            self.assertEqual(CATALOG_COLUMNS, list(catalog.columns))
            self.assertTrue(payload)
            self.assertTrue(catalog["path"].map(lambda value: Path(str(value)).parts[:2] == ("outputs", "paper")).all())
            self.assertIn("metrics", set(catalog["category"]))
            self.assertIn("model", set(catalog["category"]))
            self.assertIn("field", set(catalog["category"]))
            self.assertIn("figure", set(catalog["category"]))
            self.assertIn("stability", set(catalog["category"]))

            model_rows = query_results_catalog(outputs["csv"], kind="model", variable="temperature")
            figure_rows = query_results_catalog(outputs["csv"], kind="figure", variable="temperature")
            self.assertFalse(model_rows.empty)
            self.assertFalse(figure_rows.empty)


if __name__ == "__main__":
    unittest.main()


class StaleArtifactTest(unittest.TestCase):
    def _catalog(self, hours_old):
        newest = pd.Timestamp("2026-07-20 21:00")
        return pd.DataFrame([
            dict(artifact_id=f"a{i}", updated_at=(newest - pd.Timedelta(hours=h)).isoformat())
            for i, h in enumerate(hours_old)
        ])

    def test_leftovers_from_a_previous_run_are_flagged(self):
        """Regression: figures for an excluded station stayed indexed as current."""
        from fusion_project.results_catalog import flag_stale_artifacts

        flagged = flag_stale_artifacts(self._catalog([0, 0.5, 1100]))
        self.assertEqual(flagged["stale"].tolist(), [False, False, True])

    def test_products_from_the_same_run_are_not_flagged(self):
        from fusion_project.results_catalog import flag_stale_artifacts

        flagged = flag_stale_artifacts(self._catalog([0, 0.2, 1.5]))
        self.assertFalse(flagged["stale"].any())

    def test_age_behind_newest_is_reported(self):
        from fusion_project.results_catalog import flag_stale_artifacts

        flagged = flag_stale_artifacts(self._catalog([0, 3]))
        self.assertAlmostEqual(flagged["age_hours_behind_newest"].iloc[1], 3.0)

    def test_empty_catalog_still_declares_the_columns(self):
        from fusion_project.results_catalog import flag_stale_artifacts

        flagged = flag_stale_artifacts(pd.DataFrame())
        self.assertIn("stale", flagged.columns)
