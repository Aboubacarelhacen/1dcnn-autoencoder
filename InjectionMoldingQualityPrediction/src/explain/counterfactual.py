"""Counterfactual prescriptions for flagged injection-molding cycles.

For a high-risk cycle, search for the smallest set of process-parameter
changes that would have made the Isolation Forest classify it as normal.
The result is expressed in the original physical units (e.g. "decrease
melt cushion by 1.8 cm3") so the operator can act on it directly.

Algorithm: gradient-free greedy coordinate descent. At each step, every
candidate (feature, step_size) is tested by re-scoring with the trained
pipeline; the move with the largest score drop is applied. The search
stops when the cycle crosses the model's decision boundary, the budget
of evaluations is exhausted, or no remaining move helps.

Why not DiCE / gradient-based counterfactuals? Isolation Forest is
non-differentiable, and an operator-facing list of single-parameter
adjustments is easier to audit than a continuous multi-parameter shift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


DEFAULT_STEP_FRACTIONS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)
"""Fractions of the gap (current - median) tried at each step.

Each candidate move is `new_value = current + fraction * (median - current)`,
so 1.0 jumps the feature directly to the training median. The greedy
search picks the best of these per feature per iteration. Using gap-
fractions (instead of IQR multiples) makes the algorithm scale-free: it
works the same whether a feature is 2 IQRs or 200 IQRs from normal.
"""


@dataclass
class CounterfactualStep:
    feature: str
    direction: str  # "increase" or "decrease"
    original_value: float
    new_value: float
    delta: float

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "direction": self.direction,
            "original_value": float(self.original_value),
            "new_value": float(self.new_value),
            "delta": float(self.delta),
        }


@dataclass
class CounterfactualResult:
    success: bool
    initial_score: float
    final_score: float
    target_score: float
    steps: list[CounterfactualStep] = field(default_factory=list)
    evaluations_used: int = 0
    stop_reason: str = ""

    @property
    def n_features_changed(self) -> int:
        return len({s.feature for s in self.steps})

    def summary_table(self) -> pd.DataFrame:
        if not self.steps:
            return pd.DataFrame(
                columns=["feature", "direction", "original_value", "new_value", "delta"]
            )
        merged: dict[str, CounterfactualStep] = {}
        for step in self.steps:
            if step.feature in merged:
                prev = merged[step.feature]
                merged[step.feature] = CounterfactualStep(
                    feature=step.feature,
                    direction=step.direction,
                    original_value=prev.original_value,
                    new_value=step.new_value,
                    delta=step.new_value - prev.original_value,
                )
            else:
                merged[step.feature] = step
        return pd.DataFrame([s.to_dict() for s in merged.values()])


def compute_feature_stats(training_frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute median and IQR per feature on the training batch.

    These are the same robust statistics used by the rule-based
    explanation layer in `src.factory_mode`, kept consistent here.
    """
    stats: dict[str, dict[str, float]] = {}
    for column in training_frame.columns:
        values = training_frame[column].to_numpy(dtype=np.float64)
        median = float(np.nanmedian(values))
        q1 = float(np.nanpercentile(values, 25))
        q3 = float(np.nanpercentile(values, 75))
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr < 1e-9:
            iqr = float(np.nanstd(values)) or 1.0
        stats[column] = {"median": median, "iqr": iqr}
    return stats


def raw_anomaly_score(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return the raw anomaly score (negative decision_function) for each row.

    The boundary is at 0 — values >= 0 are classified as anomalies by
    `pipeline.predict()`, values < 0 as normal.
    """
    transformed = pipeline[:-1].transform(features)
    return -pipeline.named_steps["model"].decision_function(transformed)


def _candidate_value(
    current: float,
    median: float,
    iqr: float,
    fraction: float,
) -> tuple[float, str] | None:
    """Suggest a new value at `fraction` of the gap from `current` to `median`.

    `iqr` is unused in the calculation but kept in the signature so callers
    can pass full feature stats. With `fraction=1.0` the move lands exactly
    on the median; smaller fractions take partial steps and are tried first
    so the search prefers minimal interventions when they are sufficient.
    """
    del iqr
    gap = median - current
    if abs(gap) < 1e-9:
        return None
    new_value = current + fraction * gap
    if abs(new_value - current) < 1e-9:
        return None
    direction = "increase" if new_value > current else "decrease"
    return float(new_value), direction


def find_counterfactual(
    cycle: pd.Series,
    feature_columns: Iterable[str],
    pipeline: Pipeline,
    feature_stats: dict[str, dict[str, float]],
    target_score: float = 0.0,
    budget: int = 500,
    step_fractions: tuple[float, ...] = DEFAULT_STEP_FRACTIONS,
) -> CounterfactualResult:
    """Search for the minimum set of feature changes that drops `cycle`'s
    raw anomaly score below `target_score`.

    Returns a `CounterfactualResult` whose `steps` list, when applied in
    order, takes the original cycle to a (hopefully) normal classification.
    """
    features = list(feature_columns)
    working = cycle.copy()
    base_row = pd.DataFrame([working[features]], columns=features)
    initial = float(raw_anomaly_score(pipeline, base_row)[0])

    result = CounterfactualResult(
        success=initial < target_score,
        initial_score=initial,
        final_score=initial,
        target_score=float(target_score),
    )
    if result.success:
        result.stop_reason = "already_below_target"
        return result

    current_score = initial
    evaluations = 0
    while evaluations < budget and current_score >= target_score:
        best_move = None
        best_score = current_score
        for feature in features:
            stats = feature_stats.get(feature)
            if stats is None:
                continue
            for fraction in step_fractions:
                candidate = _candidate_value(
                    current=float(working[feature]),
                    median=stats["median"],
                    iqr=stats["iqr"],
                    fraction=fraction,
                )
                if candidate is None:
                    continue
                new_value, direction = candidate
                trial = working.copy()
                trial[feature] = new_value
                trial_row = pd.DataFrame([trial[features]], columns=features)
                score = float(raw_anomaly_score(pipeline, trial_row)[0])
                evaluations += 1
                if score < best_score - 1e-9:
                    best_score = score
                    best_move = (feature, new_value, direction, score)
                if evaluations >= budget:
                    break
            if evaluations >= budget:
                break

        if best_move is None:
            result.stop_reason = "no_helpful_move"
            break

        feature, new_value, direction, score = best_move
        original = float(working[feature])
        working[feature] = new_value
        current_score = score
        result.steps.append(
            CounterfactualStep(
                feature=feature,
                direction=direction,
                original_value=original,
                new_value=new_value,
                delta=new_value - original,
            )
        )

    result.evaluations_used = evaluations
    result.final_score = current_score
    if current_score < target_score:
        result.success = True
        if not result.stop_reason:
            result.stop_reason = "target_reached"
    elif not result.stop_reason:
        result.stop_reason = "budget_exhausted"
    return result
