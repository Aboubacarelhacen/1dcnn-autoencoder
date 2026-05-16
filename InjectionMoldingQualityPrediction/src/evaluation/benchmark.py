"""Held-out evaluation of anomaly scores against measured quality deviations.

The quality columns (part_weight, dimension_distance_a) are never used during
training. Here we use them as ground truth to test whether the anomaly scores
flag the cycles that really had off-spec quality. Three models are compared:
scalar-only (Isolation Forest), waveform-only (1D-CNN AE), and the fused
risk score. Output: precision@k, ROC-AUC, and ablation tables saved to JSON.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve


@dataclass
class ModelEvaluation:
    name: str
    precision_at_k: dict[int, float]
    roc_auc: float
    n_positive: int
    n_samples: int


def precision_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Fraction of the k highest-scoring samples that are real positives."""
    if k <= 0 or k > len(scores):
        raise ValueError(f"k must be in (0, {len(scores)}]")
    order = np.argsort(-scores)
    top_k = order[:k]
    return float(labels[top_k].sum()) / float(k)


def evaluate_model(
    name: str,
    scores: np.ndarray,
    labels: np.ndarray,
    k_values: tuple[int, ...] = (5, 10, 20, 50),
) -> ModelEvaluation:
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    p_at_k = {k: precision_at_k(scores, labels, k) for k in k_values if k <= len(scores)}
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = float(auc(fpr, tpr))
    return ModelEvaluation(
        name=name,
        precision_at_k=p_at_k,
        roc_auc=roc_auc,
        n_positive=int(labels.sum()),
        n_samples=int(len(labels)),
    )


def roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fpr, tpr, _ = roc_curve(labels, scores)
    return fpr, tpr


def summarize(evaluations: list[ModelEvaluation]) -> pd.DataFrame:
    rows = []
    for ev in evaluations:
        row = {"model": ev.name, "roc_auc": ev.roc_auc}
        for k, value in ev.precision_at_k.items():
            row[f"precision_at_{k}"] = value
        rows.append(row)
    return pd.DataFrame(rows)
