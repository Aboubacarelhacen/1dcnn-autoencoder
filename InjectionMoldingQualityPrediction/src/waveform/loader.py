"""Load injection pressure waveforms from the scatimdata wide-format CSV.

The raw file has rows = timesteps and columns = cycle IDs. The loader
transposes it into `(n_cycles, n_timesteps)` numeric arrays, handles
comma-decimal European formatting, and aligns cycle IDs as integers so the
waveform pipeline can join with the scalar pipeline by `cycle_id`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PRESSURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "external"
    / "scatimdata"
    / "dataset1"
    / "ds1_timeseries_injectionpressure.csv"
)


@dataclass
class WaveformBundle:
    """Container for a loaded waveform dataset."""

    waveforms: np.ndarray  # shape: (n_cycles, n_timesteps), float32
    cycle_ids: np.ndarray  # shape: (n_cycles,), int64
    time_axis: np.ndarray  # shape: (n_timesteps,), float64 in seconds

    @property
    def n_cycles(self) -> int:
        return int(self.waveforms.shape[0])

    @property
    def n_timesteps(self) -> int:
        return int(self.waveforms.shape[1])


def _to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(" ", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned.replace({"": np.nan, "nan": np.nan}), errors="coerce")


def load_pressure_waveforms(path: str | Path = DEFAULT_PRESSURE_PATH) -> WaveformBundle:
    """Load and transpose the wide-format pressure CSV."""
    raw = pd.read_csv(path, sep=None, engine="python")

    time_axis = _to_numeric(raw.iloc[:, 0]).to_numpy()
    cycle_columns = raw.columns[1:]
    cycle_ids = np.array([int(str(c).strip()) for c in cycle_columns], dtype=np.int64)

    values = raw.iloc[:, 1:].apply(_to_numeric).to_numpy(dtype=np.float64)
    waveforms = values.T

    if np.isnan(waveforms).any():
        waveforms = _fill_nans(waveforms)

    return WaveformBundle(
        waveforms=waveforms.astype(np.float32),
        cycle_ids=cycle_ids,
        time_axis=time_axis,
    )


def _fill_nans(waveforms: np.ndarray) -> np.ndarray:
    """Linear-interpolate NaNs within each cycle; edge NaNs use nearest valid value."""
    filled = waveforms.copy()
    for i in range(filled.shape[0]):
        row = filled[i]
        mask = np.isnan(row)
        if not mask.any():
            continue
        if mask.all():
            row[:] = 0.0
            continue
        idx = np.arange(row.size)
        row[mask] = np.interp(idx[mask], idx[~mask], row[~mask])
        filled[i] = row
    return filled


def normalize_waveforms(waveforms: np.ndarray) -> tuple[np.ndarray, dict]:
    """Z-score-normalize across the training set."""
    mean = waveforms.mean(axis=0, keepdims=True)
    std = waveforms.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    normalized = (waveforms - mean) / std
    stats = {"mean": mean, "std": std}
    return normalized.astype(np.float32), stats


def apply_normalization(waveforms: np.ndarray, stats: dict) -> np.ndarray:
    return ((waveforms - stats["mean"]) / stats["std"]).astype(np.float32)
