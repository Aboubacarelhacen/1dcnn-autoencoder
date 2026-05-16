"""Tests for the waveform anomaly detection module."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.waveform.autoencoder import (
    TrainConfig,
    WaveformAutoencoder,
    score_waveforms,
    train_autoencoder,
)
from src.waveform.loader import load_pressure_waveforms, normalize_waveforms


class WaveformLoaderTest(unittest.TestCase):
    def test_loads_real_dataset_with_expected_shape(self) -> None:
        bundle = load_pressure_waveforms()
        self.assertEqual(bundle.waveforms.ndim, 2)
        self.assertEqual(bundle.waveforms.shape[1], 2048)
        self.assertGreater(bundle.n_cycles, 1000)
        self.assertEqual(bundle.cycle_ids.shape[0], bundle.n_cycles)
        self.assertEqual(bundle.time_axis.shape[0], bundle.n_timesteps)
        self.assertFalse(np.isnan(bundle.waveforms).any())


class AutoencoderShapeTest(unittest.TestCase):
    def test_forward_pass_preserves_shape(self) -> None:
        model = WaveformAutoencoder(input_length=2048, latent_dim=64)
        model.eval()
        sample = torch.randn(4, 1, 2048)
        with torch.no_grad():
            reconstruction = model(sample)
        self.assertEqual(reconstruction.shape, sample.shape)


class AutoencoderDiscriminationTest(unittest.TestCase):
    """Trained AE should give higher MSE to perturbed signals than to clean ones."""

    def test_perturbed_signals_score_higher(self) -> None:
        rng = np.random.default_rng(0)
        n_cycles = 80
        timesteps = 2048
        t = np.linspace(0, 1, timesteps)
        base = np.sin(2 * np.pi * 3 * t)
        normal = np.tile(base, (n_cycles, 1)) + rng.normal(0, 0.05, size=(n_cycles, timesteps))

        normalized, _ = normalize_waveforms(normal.astype(np.float32))
        config = TrainConfig(epochs=10, batch_size=16, latent_dim=16)
        model, _ = train_autoencoder(normalized, config, verbose=False)

        perturbed = normal.copy()
        spike_at = rng.integers(200, timesteps - 200, size=10)
        for i, position in enumerate(spike_at):
            perturbed[i, position : position + 100] += 5.0
        perturbed_norm = (perturbed.astype(np.float32) - normal.mean(axis=0)) / (
            normal.std(axis=0) + 1e-6
        )

        normal_errors = score_waveforms(model, normalized)
        perturbed_errors = score_waveforms(model, perturbed_norm[:10].astype(np.float32))
        self.assertGreater(perturbed_errors.mean(), normal_errors.mean() * 3)


if __name__ == "__main__":
    unittest.main()
