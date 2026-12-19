import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fusion_project.model_artifacts import predict_with_model_artifact, train_final_station_models, write_model_artifacts


class ModelArtifactTest(unittest.TestCase):
    def test_train_final_station_models_writes_loadable_artifacts(self):
        rows = []
        for site_id, lat in [("53910", 35.0), ("Y3227", 35.1)]:
            for hour, wrf_temp in enumerate([10.0, 11.0, 12.0]):
                time = pd.Timestamp("2022-07-01 20:00:00") + pd.Timedelta(hours=hour)
                rows.extend(
                    [
                        {
                            "time_bjt": time,
                            "source": "wrf_les",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp,
                            "lat": lat,
                            "lon": 106.0,
                            "elev": 2000.0,
                            "qc_score": 1.0,
                        },
                        {
                            "time_bjt": time,
                            "source": "obs_disaster",
                            "site_id": site_id,
                            "variable": "temperature",
                            "value": wrf_temp + 2.0,
                            "lat": lat,
                            "lon": 106.0,
                            "elev": 2000.0,
                            "qc_score": 1.0,
                        },
                    ]
                )
        selection = pd.DataFrame({"target_variable": ["temperature"], "selected_model": ["mean"]})
        station_features = pd.DataFrame({"site_id": ["53910", "Y3227"], "terrain_height": [2100.0, 2200.0]})

        artifacts, manifest = train_final_station_models(
            pd.DataFrame(rows),
            target_variables=["temperature"],
            train_sites=["53910"],
            validation_sites=["Y3227"],
            model_selection=selection,
            station_features=station_features,
        )

        self.assertIn("temperature", artifacts)
        self.assertEqual("mean", manifest.iloc[0]["model_type"])
        self.assertEqual(6, manifest.iloc[0]["sample_count"])

        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_model_artifacts(artifacts, manifest, Path(tmp) / "outputs" / "paper", root=Path(tmp))
            self.assertTrue(outputs["manifest"].exists())
            self.assertTrue(outputs["summary"].exists())
            self.assertEqual(1, len(outputs["model_files"]))
            written_manifest = pd.read_csv(outputs["manifest"], encoding="utf-8-sig")
            self.assertIn("model_file_relative", written_manifest.columns)
            self.assertTrue(written_manifest.iloc[0]["model_file_relative"].startswith("outputs"))
            with outputs["model_files"][0].open("rb") as f:
                payload = pickle.load(f)
            prediction = predict_with_model_artifact(
                outputs["model_files"][0],
                pd.DataFrame(
                    {
                        "lat": [35.0],
                        "lon": [106.0],
                        "elev": [2000.0],
                        "qc_weight": [1.0],
                        "terrain_height": [2100.0],
                    }
                ),
                pd.Series([10.0]),
            )

        self.assertEqual("temperature", payload["metadata"]["target_variable"])
        # qc_weight and elev are excluded: qc_weight is the observation's QC weight (grid
        # has no observation); elev is a station-measured elevation the grid lacks (§三.2).
        # Only deployment-available predictors under τ=new_grid remain.
        self.assertEqual(["lat", "lon", "terrain_height"], payload["metadata"]["feature_columns"])
        self.assertIn("fusion_value", prediction.columns)


if __name__ == "__main__":
    unittest.main()
