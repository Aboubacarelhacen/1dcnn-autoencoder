"""Fuse scalar and waveform anomaly scores into a single risk score.

The scalar Isolation Forest and the waveform 1D-CNN autoencoder produce
anomaly signals on different scales (one is a tree-based decision function,
the other is reconstruction MSE). They are first put on the same scale via
z-scoring, then combined with a weighted sum, and finally min-max scaled to
[0, 1] so the result is interpretable as a risk score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FusionResult:
    """Aligned per-cycle scores and fused risk output."""

    table: pd.DataFrame  # columns: cycle_id, scalar_score, waveform_score, fused_score, fused_risk_score, risk_level
    weight_scalar: float
    weight_waveform: float

    @property
    def cycle_ids(self) -> np.ndarray:
        return self.table["cycle_id"].to_numpy()


def _zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    mu = float(np.nanmean(arr))
    sd = float(np.nanstd(arr))
    if sd < 1e-9:
        return np.zeros_like(arr)
    return (arr - mu) / sd


def _min_max(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _risk_level(score: float) -> str:
    if score >= 0.90:
        return "high"
    if score >= 0.75:
        return "medium"
    return "low"


def align_scores(
    scalar: pd.Series,
    waveform: pd.Series,
) -> pd.DataFrame:
    """Inner-join scalar and waveform scores by cycle_id.

    Both inputs must be pd.Series indexed by cycle_id. Cycles missing from
    either modality are dropped from the fused output.
    """
    if not isinstance(scalar.index, pd.Index) or not isinstance(waveform.index, pd.Index):
        raise TypeError("scalar and waveform must be pd.Series indexed by cycle_id")
    aligned = pd.concat({"scalar_score": scalar, "waveform_score": waveform}, axis=1).dropna()
    aligned.index.name = "cycle_id"
    return aligned.reset_index()


def _percentile_rank(values: np.ndarray) -> np.ndarray:
    """Convert raw scores to their empirical CDF rank in [0, 1].

    Robust to heavy tails because it only uses ordering, not magnitude. This
    is the right transform when fusing scores with very different
    distributions (e.g. tree-based decision values and reconstruction MSE).
    """
    arr = np.asarray(values, dtype=np.float64)
    ranks = pd.Series(arr).rank(method="average").to_numpy()
    return (ranks - 1.0) / max(len(ranks) - 1, 1)


def fuse_scores(
    scalar: pd.Series,
    waveform: pd.Series,
    weight_scalar: float = 0.5,
    method: str = "rank",
) -> FusionResult:
    """Combine two anomaly signals into a single risk score on [0, 1].

    `method='rank'` (default) converts each score to its percentile rank,
    then takes a weighted average. This is robust to heavy-tailed scores —
    relevant here because reconstruction MSE has a very long right tail
    while the Isolation Forest decision values are roughly Gaussian.

    `method='zscore'` z-scores each modality and takes a weighted sum.
    Kept for comparison; it underperforms rank fusion on heavy-tailed inputs.
    """
    if not 0.0 <= weight_scalar <= 1.0:
        raise ValueError("weight_scalar must be in [0, 1]")
    if method not in {"rank", "zscore"}:
        raise ValueError("method must be 'rank' or 'zscore'")
    weight_waveform = 1.0 - weight_scalar

    aligned = align_scores(scalar, waveform)
    if method == "rank":
        scalar_t = _percentile_rank(aligned["scalar_score"].to_numpy())
        waveform_t = _percentile_rank(aligned["waveform_score"].to_numpy())
    else:
        scalar_t = _zscore(aligned["scalar_score"].to_numpy())
        waveform_t = _zscore(aligned["waveform_score"].to_numpy())
    fused = weight_scalar * scalar_t + weight_waveform * waveform_t
    fused_risk = _min_max(fused)

    table = aligned.copy()
    table["fused_score"] = fused
    table["fused_risk_score"] = fused_risk
    table["risk_level"] = [_risk_level(score) for score in fused_risk]

    return FusionResult(
        table=table,
        weight_scalar=float(weight_scalar),
        weight_waveform=float(weight_waveform),
    )


def fit_fusion_weight(
    scalar: pd.Series,
    waveform: pd.Series,
    target: pd.Series,
    candidate_weights: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Pick the scalar weight that maximizes Spearman correlation with `target`.

    `target` should be a continuous quality-deviation series (not the binary
    flag), indexed by cycle_id. Candidates default to a 21-point grid on
    [0, 1]. Returns `(best_weight, diagnostics)`.
    """
    grid = candidate_weights if candidate_weights is not None else np.linspace(0.0, 1.0, 21)

    aligned = align_scores(scalar, waveform)
    aligned = aligned.merge(
        target.rename("target").reset_index(),
        left_on="cycle_id",
        right_on=target.index.name or "cycle_id",
        how="inner",
    ).dropna()
    if aligned.empty:
        return 0.5, {"reason": "no overlap with target", "tried": list(grid)}

    scalar_z = _zscore(aligned["scalar_score"].to_numpy())
    waveform_z = _zscore(aligned["waveform_score"].to_numpy())
    target_vals = aligned["target"].to_numpy()

    best_weight = 0.5
    best_corr = -np.inf
    log = []
    for weight in grid:
        fused = weight * scalar_z + (1.0 - weight) * waveform_z
        order = pd.Series(fused).rank().to_numpy()
        target_rank = pd.Series(target_vals).rank().to_numpy()
        corr = float(np.corrcoef(order, target_rank)[0, 1])
        log.append({"weight_scalar": float(weight), "spearman": corr})
        if corr > best_corr:
            best_corr = corr
            best_weight = float(weight)
    return best_weight, {"best_spearman": best_corr, "grid": log}
