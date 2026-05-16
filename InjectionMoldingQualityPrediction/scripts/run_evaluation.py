"""Run the held-out evaluation comparing scalar, waveform, and fused models.

Run from project root:
    python -m scripts.run_evaluation
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.benchmark import evaluate_model, roc_points, summarize
from src.factory_mode import load_scatim_dataset1, score_factory_anomalies
from src.waveform.autoencoder import load_model, score_waveforms
from src.waveform.fusion import fuse_scores
from src.waveform.loader import (
    apply_normalization,
    load_pressure_waveforms,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_PATH = PROJECT_ROOT / "reports" / "results.json"

K_VALUES = (5, 10, 20, 50)


def build_aligned_dataframe() -> tuple[pd.DataFrame, dict]:
    """Build a cycle-aligned dataframe with scalar / waveform / quality columns."""
    scalar_df = load_scatim_dataset1()
    enriched, profile, _ = score_factory_anomalies(scalar_df, contamination=0.08)

    if "cycle_id" not in enriched.columns:
        enriched = enriched.copy()
        enriched["cycle_id"] = np.arange(len(enriched), dtype="int64")
    else:
        enriched["cycle_id"] = enriched["cycle_id"].astype("int64")

    if "quality_deviation_score" not in enriched.columns:
        raise RuntimeError(
            "quality_deviation_score is missing from the scalar pipeline output. "
            "Quality columns must be present in the source CSV."
        )

    bundle = load_pressure_waveforms()
    mean = np.load(MODELS_DIR / "waveform_normalization_mean.npy")
    std = np.load(MODELS_DIR / "waveform_normalization_std.npy")
    normalized = apply_normalization(bundle.waveforms, {"mean": mean, "std": std})

    model = load_model(MODELS_DIR / "waveform_ae.pt")
    waveform_scores = score_waveforms(model, normalized)

    waveform_df = pd.DataFrame(
        {"cycle_id": bundle.cycle_ids.astype("int64"), "waveform_score": waveform_scores}
    )

    merged = enriched.merge(waveform_df, on="cycle_id", how="inner")
    merged = merged.dropna(
        subset=["anomaly_risk_score", "waveform_score", "quality_deviation_score"]
    ).reset_index(drop=True)

    info = {
        "n_cycles_total_scalar": int(len(enriched)),
        "n_cycles_total_waveform": int(len(waveform_df)),
        "n_cycles_aligned": int(len(merged)),
        "n_quality_columns": int(len(profile.quality_columns)),
        "quality_columns": list(profile.quality_columns),
    }
    return merged, info


def plot_score_distributions(scalar, waveform, fused, labels, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, scores, name in zip(
        axes, [scalar, waveform, fused], ["Scalar (IF)", "Waveform (AE)", "Fused"]
    ):
        ax.hist(scores[labels == 0], bins=40, alpha=0.6, label="quality OK", color="tab:blue")
        ax.hist(scores[labels == 1], bins=40, alpha=0.6, label="quality deviation", color="tab:red")
        ax.set_title(name)
        ax.set_xlabel("anomaly score")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.suptitle("Anomaly score distributions, by held-out quality label", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_roc_curves(evaluations, scores_by_name, labels, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for ev in evaluations:
        fpr, tpr = roc_points(scores_by_name[ev.name], labels)
        ax.plot(fpr, tpr, label=f"{ev.name}  AUC={ev.roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC: anomaly score vs measured quality deviation")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_precision_at_k(evaluations, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.25
    x = np.arange(len(K_VALUES))
    for i, ev in enumerate(evaluations):
        heights = [ev.precision_at_k[k] for k in K_VALUES]
        ax.bar(x + (i - 1) * width, heights, width=width, label=ev.name)
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in K_VALUES])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("precision@k")
    ax.set_title("Precision@k against held-out quality label")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_weight_sensitivity(scalar_z, waveform_z, labels, path: Path) -> list:
    grid = np.linspace(0.0, 1.0, 21)
    aucs = []
    for w in grid:
        fused = w * scalar_z + (1.0 - w) * waveform_z
        ev = evaluate_model("temp", fused, labels)
        aucs.append(ev.roc_auc)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, aucs, marker="o")
    ax.set_xlabel("weight on scalar score (1 - waveform weight)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Sensitivity of fused ROC-AUC to mixing weight")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return [{"weight_scalar": float(w), "roc_auc": float(a)} for w, a in zip(grid, aucs)]


def main() -> None:
    start = time.time()
    print("Building aligned evaluation table...")
    table, info = build_aligned_dataframe()
    print(f"  aligned cycles: {info['n_cycles_aligned']}")
    print(f"  quality columns used as ground truth: {info['quality_columns']}")

    labels = (table["quality_deviation_flag"].astype(bool).astype(int)).to_numpy()
    print(f"  positive rate (quality_deviation_flag): {labels.mean():.3f}")

    scalar_series = pd.Series(
        table["anomaly_risk_score"].to_numpy(), index=table["cycle_id"], name="scalar_score"
    )
    waveform_series = pd.Series(
        table["waveform_score"].to_numpy(), index=table["cycle_id"], name="waveform_score"
    )
    fused_rank = fuse_scores(scalar_series, waveform_series, weight_scalar=0.5, method="rank")
    fused_zscore = fuse_scores(scalar_series, waveform_series, weight_scalar=0.5, method="zscore")
    fused_rank_df = fused_rank.table.set_index("cycle_id").loc[table["cycle_id"]].reset_index()
    fused_z_df = fused_zscore.table.set_index("cycle_id").loc[table["cycle_id"]].reset_index()

    scalar_scores = scalar_series.loc[table["cycle_id"]].to_numpy()
    waveform_scores = waveform_series.loc[table["cycle_id"]].to_numpy()
    fused_rank_scores = fused_rank_df["fused_risk_score"].to_numpy()
    fused_z_scores = fused_z_df["fused_risk_score"].to_numpy()

    ev_scalar = evaluate_model("Scalar (IF)", scalar_scores, labels, K_VALUES)
    ev_waveform = evaluate_model("Waveform (AE)", waveform_scores, labels, K_VALUES)
    ev_fused_rank = evaluate_model("Fused (rank)", fused_rank_scores, labels, K_VALUES)
    ev_fused_z = evaluate_model("Fused (z-score)", fused_z_scores, labels, K_VALUES)
    evaluations = [ev_scalar, ev_waveform, ev_fused_z, ev_fused_rank]

    print()
    print(summarize(evaluations).to_string(index=False))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_score_distributions(
        scalar_scores, waveform_scores, fused_rank_scores, labels,
        FIGURES_DIR / "score_distribution.png",
    )
    plot_roc_curves(
        evaluations,
        {
            "Scalar (IF)": scalar_scores,
            "Waveform (AE)": waveform_scores,
            "Fused (z-score)": fused_z_scores,
            "Fused (rank)": fused_rank_scores,
        },
        labels,
        FIGURES_DIR / "roc_curves.png",
    )
    plot_precision_at_k(evaluations, FIGURES_DIR / "ablation_bars.png")

    from src.waveform.fusion import _percentile_rank
    scalar_r = _percentile_rank(scalar_scores)
    waveform_r = _percentile_rank(waveform_scores)
    sensitivity = plot_weight_sensitivity(
        scalar_r, waveform_r, labels, FIGURES_DIR / "fusion_weight_sensitivity.png"
    )

    results: dict = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())

    def serialize(ev):
        return {
            "roc_auc": ev.roc_auc,
            "precision_at_k": {str(k): v for k, v in ev.precision_at_k.items()},
            "n_positive": ev.n_positive,
            "n_samples": ev.n_samples,
        }

    results["evaluation"] = {
        "alignment": info,
        "labels": {
            "source": "quality_deviation_flag from scalar pipeline (robust z-score on weight + distanceA, threshold=3.0)",
            "positive_rate": float(labels.mean()),
        },
        "models": {
            "scalar_isolation_forest": serialize(ev_scalar),
            "waveform_autoencoder": serialize(ev_waveform),
            "fused_zscore_50_50": serialize(ev_fused_z),
            "fused_rank_50_50": serialize(ev_fused_rank),
        },
        "weight_sensitivity_rank": sensitivity,
        "seconds": round(time.time() - start, 1),
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print()
    print(f"Saved figures: {FIGURES_DIR}")
    print(f"Updated:       {RESULTS_PATH}")


if __name__ == "__main__":
    main()
