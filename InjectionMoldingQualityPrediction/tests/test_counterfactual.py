"""Tests for the counterfactual prescription module."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.explain.counterfactual import (
    compute_feature_stats,
    find_counterfactual,
    raw_anomaly_score,
)


def _train_pipeline(frame: pd.DataFrame) -> Pipeline:
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", IsolationForest(n_estimators=200, contamination=0.05, random_state=0)),
        ]
    )
    pipeline.fit(frame)
    return pipeline


class CounterfactualTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        n_normal = 400
        n_outlier = 20
        self.features = ["temp_a", "pressure_b", "time_c"]
        normal = pd.DataFrame(
            {
                "temp_a": rng.normal(200, 5, size=n_normal),
                "pressure_b": rng.normal(80, 3, size=n_normal),
                "time_c": rng.normal(2.0, 0.1, size=n_normal),
            }
        )
        outliers = pd.DataFrame(
            {
                "temp_a": rng.normal(200, 5, size=n_outlier),
                "pressure_b": rng.normal(80, 3, size=n_outlier),
                "time_c": rng.uniform(4.0, 8.0, size=n_outlier),
            }
        )
        self.normal_frame = normal
        train_frame = pd.concat([normal, outliers], ignore_index=True)
        self.pipeline = _train_pipeline(train_frame)
        self.stats = compute_feature_stats(normal)

    def test_already_normal_cycle_returns_no_steps(self) -> None:
        cycle = self.normal_frame.iloc[0]
        result = find_counterfactual(
            cycle=cycle,
            feature_columns=self.features,
            pipeline=self.pipeline,
            feature_stats=self.stats,
        )
        if result.initial_score < 0:
            self.assertTrue(result.success)
            self.assertEqual(result.steps, [])
            self.assertEqual(result.stop_reason, "already_below_target")

    def test_counterfactual_targets_the_truly_abnormal_feature(self) -> None:
        candidates = pd.DataFrame(
            {
                "temp_a": [200.0] * 20,
                "pressure_b": [80.0] * 20,
                "time_c": np.linspace(3.0, 25.0, 20),
            }
        )
        scores = raw_anomaly_score(self.pipeline, candidates)
        positive = np.where(scores >= 0)[0]
        self.assertGreater(len(positive), 0, "synthetic outliers were not flagged")
        cycle = candidates.iloc[positive[0]]

        result = find_counterfactual(
            cycle=cycle,
            feature_columns=self.features,
            pipeline=self.pipeline,
            feature_stats=self.stats,
        )
        self.assertGreaterEqual(result.initial_score, 0.0)
        self.assertTrue(result.success, f"CF failed: {result}")
        summary = result.summary_table()
        self.assertIn("time_c", set(summary["feature"]))
        time_c_row = summary[summary["feature"] == "time_c"].iloc[0]
        self.assertEqual(time_c_row["direction"], "decrease")

    def test_budget_is_respected(self) -> None:
        cycle = pd.Series({"temp_a": 250.0, "pressure_b": 120.0, "time_c": 5.0})
        result = find_counterfactual(
            cycle=cycle,
            feature_columns=self.features,
            pipeline=self.pipeline,
            feature_stats=self.stats,
            budget=4,
        )
        self.assertLessEqual(result.evaluations_used, 4)

    def test_raw_score_threshold_aligns_with_predict(self) -> None:
        cycle = self.normal_frame.iloc[:5]
        scores = raw_anomaly_score(self.pipeline, cycle)
        predictions = self.pipeline.predict(cycle)
        for score, pred in zip(scores, predictions):
            if pred == 1:
                self.assertLess(score, 0.0)
            else:
                self.assertGreaterEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
