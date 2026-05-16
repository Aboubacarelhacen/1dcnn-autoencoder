"""Tests for flexible factory-mode anomaly scoring."""

from __future__ import annotations

import unittest

from src.factory_mode import (
    infer_factory_profile,
    load_scatim_dataset1,
    normalize_factory_columns,
    score_factory_anomalies,
)


class FactoryModeTest(unittest.TestCase):
    """Verify scatimdata ingestion and factory anomaly scoring."""

    def setUp(self) -> None:
        self.raw = load_scatim_dataset1().head(200)

    def test_scatim_columns_are_normalized(self) -> None:
        normalized = normalize_factory_columns(self.raw)

        self.assertIn("max_injection_pressure", normalized.columns)
        self.assertIn("part_weight", normalized.columns)
        self.assertTrue(normalized["max_injection_pressure"].notna().any())

    def test_profile_detects_process_and_quality_columns(self) -> None:
        profile = infer_factory_profile(self.raw)

        self.assertGreaterEqual(len(profile.process_columns), 10)
        self.assertIn("part_weight", profile.quality_columns)
        self.assertIn("dimension_distance_a", profile.quality_columns)

    def test_factory_anomaly_scoring_outputs_sellable_columns(self) -> None:
        enriched, profile, _ = score_factory_anomalies(self.raw, contamination=0.08)

        self.assertEqual(len(enriched), len(self.raw))
        self.assertGreaterEqual(len(profile.process_columns), 10)
        for column in [
            "anomaly_risk_score",
            "risk_level",
            "predicted_process_status",
            "inspection_hypothesis",
            "top_abnormal_feature_1",
            "quality_deviation_score",
        ]:
            self.assertIn(column, enriched.columns)


if __name__ == "__main__":
    unittest.main()
