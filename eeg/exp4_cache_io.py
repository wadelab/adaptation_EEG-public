#!/usr/bin/env python3
"""Shared cache discovery/loading helpers for exp4 luminance EEG."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mne
import pandas as pd
from pandas.errors import EmptyDataError


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DATA_ROOT = Path(
    os.environ.get("ADAPTATION_EEG_RAW_DATA_ROOT", REPOSITORY_ROOT / "data" / "eeg" / "raw")
)
DEFAULT_CACHE_ROOT = Path(
    os.environ.get("ADAPTATION_EEG_CACHE_ROOT", REPOSITORY_ROOT / "data" / "eeg" / "cache_200hz")
)
SFREQ_TAG = "200hz"
RAW_SUFFIX = f"_annotated_{SFREQ_TAG}_raw.fif"
INTERVALS_SUFFIX = f"_intervals_{SFREQ_TAG}.csv"


@dataclass(frozen=True)
class RecordingSource:
    recording_id: str
    cnt_path: Optional[Path]
    trg_path: Optional[Path]
    raw_fif: Optional[Path]
    intervals_csv: Optional[Path]


@dataclass
class CachedPhaseInterval:
    phase: str
    start_sample: int
    end_sample: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    condition_code: Optional[int]
    condition_contrast: Optional[float]
    trial_index: int


def discover_raw_recordings(data_root: Path) -> dict[str, tuple[Path, Path]]:
    if not data_root.exists():
        return {}
    pairs = {}
    for cnt_path in sorted(data_root.glob("**/*.cnt")):
        trg_path = cnt_path.with_suffix(".trg")
        if trg_path.exists():
            pairs[cnt_path.stem] = (cnt_path, trg_path)
    return pairs


def cache_paths_for_recording(raw_fif: Path) -> dict[str, Path]:
    recording_id = raw_fif.name.removesuffix(RAW_SUFFIX)
    return {
        "raw_fif": raw_fif,
        "intervals_csv": raw_fif.with_name(f"{recording_id}{INTERVALS_SUFFIX}"),
    }


def discover_cached_recordings(cache_root: Path) -> dict[str, dict[str, Path]]:
    if not cache_root.exists():
        return {}
    cached = {}
    for raw_fif in sorted(cache_root.glob(f"**/*{RAW_SUFFIX}")):
        recording_id = raw_fif.name.removesuffix(RAW_SUFFIX)
        paths = cache_paths_for_recording(raw_fif)
        if paths["intervals_csv"].exists():
            cached[recording_id] = paths
    return cached


def discover_recording_sources(data_root: Path, cache_root: Path) -> list[RecordingSource]:
    raw_pairs = discover_raw_recordings(data_root)
    cached = discover_cached_recordings(cache_root)

    all_ids = sorted(set(raw_pairs) | set(cached))
    sources = []
    for recording_id in all_ids:
        cnt_path = None
        trg_path = None
        if recording_id in raw_pairs:
            cnt_path, trg_path = raw_pairs[recording_id]
        raw_fif = cached.get(recording_id, {}).get("raw_fif")
        intervals_csv = cached.get(recording_id, {}).get("intervals_csv")
        sources.append(
            RecordingSource(
                recording_id=recording_id,
                cnt_path=cnt_path,
                trg_path=trg_path,
                raw_fif=raw_fif,
                intervals_csv=intervals_csv,
            )
        )
    return sources


def load_raw_auto(cnt_path: Path) -> tuple[mne.io.BaseRaw, str]:
    try:
        return mne.io.read_raw_cnt(cnt_path, preload=True, verbose=False), "read_raw_cnt"
    except Exception:
        return mne.io.read_raw_ant(cnt_path, preload=True, verbose=False), "read_raw_ant"


def load_cached_raw(raw_fif: Path) -> mne.io.BaseRaw:
    return mne.io.read_raw_fif(raw_fif, preload=True, verbose=False)


def _maybe_int(value) -> Optional[int]:
    if pd.isna(value):
        return None
    return int(value)


def _maybe_float(value) -> Optional[float]:
    if pd.isna(value):
        return None
    return float(value)


def load_cached_intervals(intervals_csv: Path) -> list[CachedPhaseInterval]:
    try:
        df = pd.read_csv(intervals_csv)
    except EmptyDataError:
        return []
    intervals = []
    for row in df.itertuples(index=False):
        start_sample = getattr(row, "start_sample_cached", getattr(row, "start_sample"))
        end_sample = getattr(row, "end_sample_cached", getattr(row, "end_sample"))
        duration_s = getattr(row, "duration_s_cached", getattr(row, "duration_s"))
        intervals.append(
            CachedPhaseInterval(
                phase=str(row.phase),
                start_sample=int(start_sample),
                end_sample=int(end_sample),
                start_time_s=float(row.start_time_s),
                end_time_s=float(row.end_time_s),
                duration_s=float(duration_s),
                condition_code=_maybe_int(row.condition_code),
                condition_contrast=_maybe_float(row.condition_contrast),
                trial_index=int(row.trial_index),
            )
        )
    return intervals
