"""Waveform anomaly detection module.

Provides a 1D CNN autoencoder trained on injection pressure curves to score
each cycle by reconstruction error, complementing the scalar Isolation Forest
pipeline in `src.factory_mode`.
"""
