#!/usr/bin/env python3
"""Shared FFT QC helpers for exp4 luminance EEG."""

from __future__ import annotations

import numpy as np


def usable_bin_indices(n_bins: int, drop_first_bin: bool = True) -> range:
    start = 1 if drop_first_bin and n_bins > 0 else 0
    return range(start, n_bins)


def count_usable_bins(n_bins: int, drop_first_bin: bool = True) -> int:
    return len(usable_bin_indices(n_bins, drop_first_bin=drop_first_bin))


def variance_reject_mask(segments: np.ndarray, z_threshold: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """Return a robust keep mask for bins with non-outlying variance.

    Parameters
    ----------
    segments
        Array shaped ``(n_bins, n_channels, n_times)`` or ``(n_bins, n_times)``.
    z_threshold
        Two-sided robust z-score threshold applied to log10 pooled variance.
    """

    if segments.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D segments array, got shape {segments.shape}")
    if segments.shape[0] == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)

    variances = np.var(segments, axis=-1)
    if variances.ndim == 2:
        pooled = np.median(variances, axis=1)
    else:
        pooled = variances

    pooled = np.maximum(pooled.astype(float), np.finfo(float).tiny)
    log_var = np.log10(pooled)
    median = float(np.median(log_var))
    mad = float(np.median(np.abs(log_var - median)))

    if not np.isfinite(mad) or mad < 1e-12:
        keep = np.ones(log_var.shape[0], dtype=bool)
    else:
        robust_z = 0.6744897501960817 * (log_var - median) / mad
        keep = np.abs(robust_z) <= float(z_threshold)

    return keep, pooled
