"""Smoke tests for uploaded dataset validation and prediction."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from src.data_validation import validate_and_prepare_dataset
from src.predict import predict_uploaded_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "injection_molding_cleaned.csv"


class UploadPredictionFlowTest(unittest.TestCase):
    """Verify that uploaded CSV-like data can be validated and predicted."""

    def setUp(self) -> None:
        self.sample = pd.read_csv(SAMPLE_DATA_PATH).head(20)

    def test_clean_project_dataset_predicts(self) -> None:
        enriched, report, warnings = predict_uploaded_dataset(self.sample)

        self.assertTrue(report.can_predict)
        self.assertEqual(len(enriched), len(self.sample))
        self.assertEqual(warnings, [])
        self.assertIn("predicted_label", enriched.columns)
        self.assertIn("confidence", enriched.columns)

    def test_manual_column_mapping_predicts_factory_headers(self) -> None:
        renamed = self.sample.rename(
            columns={
                "melt_temperature": "Factory Melt A",
                "mold_temperature": "Tool Temp A",
                "filling_time": "Fill Seconds",
            }
        )
        overrides = {
            "Factory Melt A": "melt_temperature",
            "Tool Temp A": "mold_temperature",
            "Fill Seconds": "filling_time",
        }

        enriched, report, _ = predict_uploaded_dataset(
            renamed,
            column_mapping_overrides=overrides,
        )

        self.assertTrue(report.can_predict)
        self.assertEqual(report.missing_columns, [])
        self.assertIn("predicted_class", enriched.columns)

    def test_blocks_when_too_many_columns_are_missing(self) -> None:
        incomplete = self.sample[["melt_temperature", "mold_temperature"]].copy()
        _, report = validate_and_prepare_dataset(incomplete, max_missing_features=3)

        self.assertFalse(report.can_predict)
        self.assertGreater(len(report.missing_columns), 3)

    def test_raw_semicolon_dataset_predicts(self) -> None:
        raw_path = PROJECT_ROOT / "data" / "raw" / "data.csv"
        raw_sample = pd.read_csv(raw_path, sep=";").head(20)

        enriched, report, _ = predict_uploaded_dataset(raw_sample)

        self.assertTrue(report.can_predict)
        self.assertEqual(report.missing_columns, [])
        self.assertIn("predicted_label", enriched.columns)


if __name__ == "__main__":
    unittest.main()
