#!/usr/bin/env python3
"""Shared channel-level QC helpers for exp4 luminance EEG."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChannelQCResult:
    requested_channels: list[str]
    kept_channels: list[str]
    dropped_channels: list[str]
    std_by_channel: dict[str, float]
    ratio_by_channel: dict[str, float]
    median_positive_std: float
    fallback_used: bool


def select_channels_by_raw_std(
    raw,
    requested_channels: list[str],
    min_ratio: float = 0.1,
    max_ratio: float = 5.0,
    min_channels: int = 2,
) -> ChannelQCResult:
    """Drop flat or extreme-variance channels before rereferencing.

    Channel QC is based on the raw per-channel standard deviation across the
    full recording. Channels are retained if their standard deviation is within
    ``[min_ratio, max_ratio]`` times the median positive standard deviation
    across the selected channels.
    """

    available = [ch for ch in requested_channels if ch in raw.ch_names]
    if not available:
        return ChannelQCResult(
            requested_channels=list(requested_channels),
            kept_channels=[],
            dropped_channels=[],
            std_by_channel={},
            ratio_by_channel={},
            median_positive_std=float("nan"),
            fallback_used=False,
        )

    data = raw.copy().pick(available).get_data()
    std_by_channel = {ch: float(np.std(arr)) for ch, arr in zip(available, data)}

    positive = [value for value in std_by_channel.values() if np.isfinite(value) and value > 0]
    if not positive:
        return ChannelQCResult(
            requested_channels=list(requested_channels),
            kept_channels=[],
            dropped_channels=list(available),
            std_by_channel=std_by_channel,
            ratio_by_channel={ch: 0.0 for ch in available},
            median_positive_std=0.0,
            fallback_used=False,
        )

    median_positive_std = float(np.median(np.asarray(positive, dtype=float)))
    ratio_by_channel = {}
    kept_channels = []
    for ch in available:
        std_value = std_by_channel[ch]
        ratio = std_value / median_positive_std if median_positive_std > 0 else 0.0
        ratio_by_channel[ch] = float(ratio)
        if np.isfinite(ratio) and std_value > 0 and float(min_ratio) <= ratio <= float(max_ratio):
            kept_channels.append(ch)

    fallback_used = False
    if len(kept_channels) < min_channels:
        positive_sorted = [ch for ch, _ in sorted(std_by_channel.items(), key=lambda item: item[1], reverse=True) if item[1] > 0]
        kept_channels = positive_sorted[: min(min_channels, len(positive_sorted))]
        fallback_used = True

    dropped_channels = [ch for ch in available if ch not in kept_channels]
    return ChannelQCResult(
        requested_channels=list(requested_channels),
        kept_channels=kept_channels,
        dropped_channels=dropped_channels,
        std_by_channel=std_by_channel,
        ratio_by_channel=ratio_by_channel,
        median_positive_std=median_positive_std,
        fallback_used=fallback_used,
    )
