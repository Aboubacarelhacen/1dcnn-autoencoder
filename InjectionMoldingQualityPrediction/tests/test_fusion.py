"""Tests for the score fusion module."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.waveform.fusion import (
    _percentile_rank,
    align_scores,
    fuse_scores,
)


class FusionAlignmentTest(unittest.TestCase):
    def test_align_keeps_only_intersecting_cycle_ids(self) -> None:
        scalar = pd.Series([0.1, 0.5, 0.9], index=[1, 2, 3], name="scalar_score")
        waveform = pd.Series([0.2, 0.6, 0.8], index=[2, 3, 4], name="waveform_score")
        aligned = align_scores(scalar, waveform)
        self.assertEqual(set(aligned["cycle_id"]), {2, 3})
        self.assertEqual(list(aligned.columns), ["cycle_id", "scalar_score", "waveform_score"])


class FusionRankRobustnessTest(unittest.TestCase):
    """Rank fusion must be robust to a single extreme outlier; z-score is not."""

    def _setup_scores(self) -> tuple[pd.Series, pd.Series]:
        rng = np.random.default_rng(0)
        n = 200
        cycle_id = np.arange(n)
        scalar = rng.normal(0, 1, size=n)
        waveform = rng.normal(0, 1, size=n)
        waveform[5] = 10_000.0  # extreme outlier in waveform only
        return (
            pd.Series(scalar, index=cycle_id),
            pd.Series(waveform, index=cycle_id),
        )

    def test_rank_fusion_score_is_bounded(self) -> None:
        scalar, waveform = self._setup_scores()
        result = fuse_scores(scalar, waveform, weight_scalar=0.5, method="rank")
        self.assertTrue(((result.table["fused_risk_score"] >= 0).all()))
        self.assertTrue(((result.table["fused_risk_score"] <= 1).all()))

    def test_rank_fusion_outlier_does_not_dominate(self) -> None:
        scalar, waveform = self._setup_scores()
        result = fuse_scores(scalar, waveform, weight_scalar=0.5, method="rank")
        outlier_rank = result.table.set_index("cycle_id").loc[5, "fused_risk_score"]
        max_other = result.table.set_index("cycle_id").drop(index=5)["fused_risk_score"].max()
        self.assertLessEqual(outlier_rank, 1.0)
        self.assertGreaterEqual(outlier_rank, max_other - 0.3)


class PercentileRankTest(unittest.TestCase):
    def test_percentile_rank_is_invariant_to_monotone_transform(self) -> None:
        raw = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        squared = raw**2
        self.assertTrue(np.allclose(_percentile_rank(raw), _percentile_rank(squared)))


if __name__ == "__main__":
    unittest.main()
