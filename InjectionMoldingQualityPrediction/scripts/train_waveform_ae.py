"""Train the waveform autoencoder on presumed-normal cycles and save artifacts.

Run from the project root:
    python -m scripts.train_waveform_ae
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.factory_mode import load_scatim_dataset1, score_factory_anomalies
from src.waveform.autoencoder import (
    TrainConfig,
    save_model,
    score_waveforms,
    train_autoencoder,
)
from src.waveform.loader import load_pressure_waveforms, normalize_waveforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_PATH = PROJECT_ROOT / "reports" / "results.json"


def align_scalar_to_waveform(enriched, cycle_ids: np.ndarray) -> np.ndarray:
    if "cycle_id" in enriched.columns:
        ids = enriched["cycle_id"].astype("int64").to_numpy()
    else:
        ids = np.arange(len(enriched), dtype="int64")
    id_to_score = dict(zip(ids, enriched["anomaly_risk_score"].to_numpy()))
    return np.array([id_to_score.get(int(cid), np.nan) for cid in cycle_ids])


def plot_reconstructions(
    waveforms: np.ndarray,
    reconstructions: np.ndarray,
    time_axis: np.ndarray,
    errors: np.ndarray,
    output_path: Path,
) -> None:
    order = np.argsort(errors)
    normal_idx = order[:3]
    abnormal_idx = order[-3:]

    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
    for col, idx in enumerate(normal_idx):
        ax = axes[0, col]
        ax.plot(time_axis, waveforms[idx], label="actual", color="tab:blue")
        ax.plot(time_axis, reconstructions[idx], label="reconstruction", color="tab:orange", linestyle="--")
        ax.set_title(f"Normal cycle  (MSE={errors[idx]:.3f})")
        if col == 0:
            ax.set_ylabel("Normalized pressure")
        ax.legend(fontsize=8)
    for col, idx in enumerate(abnormal_idx):
        ax = axes[1, col]
        ax.plot(time_axis, waveforms[idx], label="actual", color="tab:blue")
        ax.plot(time_axis, reconstructions[idx], label="reconstruction", color="tab:red", linestyle="--")
        ax.set_title(f"Abnormal cycle  (MSE={errors[idx]:.3f})")
        ax.set_xlabel("time (s)")
        if col == 0:
            ax.set_ylabel("Normalized pressure")
        ax.legend(fontsize=8)
    fig.suptitle("Waveform autoencoder: best vs worst reconstructions", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def main() -> None:
    start = time.time()
    print("Loading scalar data...")
    scalar_df = load_scatim_dataset1()

    print("Scoring scalar anomalies with Isolation Forest...")
    enriched, _, _ = score_factory_anomalies(scalar_df, contamination=0.08)

    print("Loading pressure waveforms...")
    bundle = load_pressure_waveforms()

    aligned_scores = align_scalar_to_waveform(enriched, bundle.cycle_ids)
    valid = np.isfinite(aligned_scores)
    threshold = np.nanpercentile(aligned_scores[valid], 80)
    normal_mask = valid & (aligned_scores <= threshold)

    normalized, stats = normalize_waveforms(bundle.waveforms)
    train_set = normalized[normal_mask]
    print(f"Training set: {train_set.shape[0]} cycles (bottom-80% scalar score).")

    config = TrainConfig(epochs=40, batch_size=32, latent_dim=64)
    model, history = train_autoencoder(train_set, config, verbose=True)

    errors = score_waveforms(model, normalized)
    print(
        f"Per-cycle MSE: min={errors.min():.4f} "
        f"p50={np.median(errors):.4f} "
        f"p95={np.percentile(errors, 95):.4f} "
        f"max={errors.max():.4f}"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_model(model, MODELS_DIR / "waveform_ae.pt")
    np.save(MODELS_DIR / "waveform_normalization_mean.npy", stats["mean"])
    np.save(MODELS_DIR / "waveform_normalization_std.npy", stats["std"])

    import torch
    sorted_idx = np.argsort(errors)
    showcase_idx = np.concatenate([sorted_idx[:3], sorted_idx[-3:]])
    model.eval()
    with torch.no_grad():
        sample_input = torch.from_numpy(normalized[showcase_idx]).unsqueeze(1)
        sample_recon = model(sample_input).squeeze(1).cpu().numpy()
    plot_reconstructions(
        normalized[showcase_idx],
        sample_recon,
        bundle.time_axis,
        errors[showcase_idx],
        FIGURES_DIR / "waveform_reconstruction_examples.png",
    )

    results: dict = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())
    results.setdefault("waveform_autoencoder", {}).update(
        {
            "n_training_cycles": int(train_set.shape[0]),
            "n_total_cycles": int(normalized.shape[0]),
            "best_val_loss": history["best_val_loss"],
            "per_cycle_mse_p50": float(np.median(errors)),
            "per_cycle_mse_p95": float(np.percentile(errors, 95)),
            "per_cycle_mse_max": float(errors.max()),
            "training_seconds": round(time.time() - start, 1),
            "config": {
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "latent_dim": config.latent_dim,
                "learning_rate": config.learning_rate,
            },
        }
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print(f"Saved: {MODELS_DIR / 'waveform_ae.pt'}")
    print(f"Saved: {FIGURES_DIR / 'waveform_reconstruction_examples.png'}")
    print(f"Saved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
