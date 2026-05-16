"""1D CNN autoencoder for injection pressure waveforms.

The encoder applies four stride-2 convolutions to compress a length-2048
pressure curve into a 64-dim latent vector. The decoder mirrors the encoder
with transposed convolutions. The model is trained on cycles that the scalar
Isolation Forest treats as normal, so reconstruction error on unseen cycles
becomes an independent waveform-based anomaly signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 1e-3
    latent_dim: int = 64
    weight_decay: float = 1e-5
    early_stop_patience: int = 5
    val_fraction: float = 0.15
    seed: int = 42


class WaveformAutoencoder(nn.Module):
    def __init__(self, input_length: int = 2048, latent_dim: int = 64):
        super().__init__()
        self.input_length = input_length
        self.latent_dim = latent_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
        )
        encoded_length = input_length // 16
        self.flat_size = 16 * encoded_length
        self.encoder_fc = nn.Linear(self.flat_size, latent_dim)
        self.decoder_fc = nn.Linear(latent_dim, self.flat_size)
        self._encoded_length = encoded_length
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(16, 32, kernel_size=8, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 32, kernel_size=8, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=8, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(16, 1, kernel_size=8, stride=2, padding=3),
        )

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.encoder_conv(waveform)
        flat = features.flatten(start_dim=1)
        return self.encoder_fc(flat)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        flat = self.decoder_fc(latent)
        features = flat.view(flat.size(0), 16, self._encoded_length)
        return self.decoder_conv(features)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(waveform))


def _to_tensor(waveforms: np.ndarray) -> torch.Tensor:
    if waveforms.ndim != 2:
        raise ValueError("Expected waveforms of shape (n_cycles, n_timesteps)")
    return torch.from_numpy(waveforms.astype(np.float32)).unsqueeze(1)


def train_autoencoder(
    waveforms: np.ndarray,
    config: TrainConfig | None = None,
    verbose: bool = True,
) -> tuple[WaveformAutoencoder, dict]:
    """Train the autoencoder on presumed-normal waveforms.

    The caller is expected to pass an already-filtered "normal" subset
    (e.g. the cycles whose scalar anomaly score sits in the bottom 80%).
    """
    config = config or TrainConfig()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    n = waveforms.shape[0]
    indices = rng.permutation(n)
    n_val = max(1, int(n * config.val_fraction))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_tensor = _to_tensor(waveforms[train_idx])
    val_tensor = _to_tensor(waveforms[val_idx])

    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = WaveformAutoencoder(input_length=waveforms.shape[1], latent_dim=config.latent_dim)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    loss_fn = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state: dict | None = None
    patience_left = config.early_stop_patience

    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for (batch,) in train_loader:
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = loss_fn(reconstruction, batch)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * batch.size(0)
            seen += batch.size(0)
        train_loss = running / max(seen, 1)

        model.eval()
        with torch.no_grad():
            val_reconstruction = model(val_tensor)
            val_loss = float(loss_fn(val_reconstruction, val_tensor).item())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if verbose:
            print(f"epoch {epoch:3d}  train {train_loss:.5f}  val {val_loss:.5f}")

        if val_loss + 1e-6 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_left = config.early_stop_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                if verbose:
                    print(f"early stop at epoch {epoch} (best val {best_val:.5f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_loss"] = best_val
    return model, history


def score_waveforms(model: WaveformAutoencoder, waveforms: np.ndarray) -> np.ndarray:
    """Return per-cycle mean-squared reconstruction error."""
    model.eval()
    tensor = _to_tensor(waveforms)
    errors = np.zeros(tensor.size(0), dtype=np.float64)
    with torch.no_grad():
        chunk = 64
        for start in range(0, tensor.size(0), chunk):
            batch = tensor[start : start + chunk]
            reconstruction = model(batch)
            per_cycle = ((reconstruction - batch) ** 2).mean(dim=(1, 2))
            errors[start : start + per_cycle.numel()] = per_cycle.cpu().numpy()
    return errors


def save_model(model: WaveformAutoencoder, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_length": model.input_length,
            "latent_dim": model.latent_dim,
        },
        path,
    )


def load_model(path: str | Path) -> WaveformAutoencoder:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = WaveformAutoencoder(
        input_length=payload["input_length"],
        latent_dim=payload["latent_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
