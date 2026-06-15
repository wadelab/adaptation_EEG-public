#!/usr/bin/env python3
"""Exp4 luminance SSVEP EEG pipeline.

Pipeline steps:
1. Read raw EEG `.cnt` files and corresponding `.trg` trigger files.
2. Convert to MNE-compatible `Raw` objects with interval annotations.
3. Extract phase epochs for pre-probe, adaptation, and post-probe periods.
4. Split each phase interval into 1-second bins.
5. Compute FFT amplitudes at 2F for each 1-second bin.

Outputs per recording:
- `<recording>_annotated_raw.fif`
- `<recording>_<phase>-epo.fif` for each phase with valid intervals
- `<recording>_bins1s-epo.fif`
- `<recording>_intervals.csv`
- `<recording>_fft_1s_bins.csv`

Dependencies (run with uv):
  uv run --with mne --with pandas python eeg/exp4_ssvep_pipeline.py --help
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import mne
import numpy as np
import pandas as pd

from exp4_cache_io import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_RAW_DATA_ROOT,
    RecordingSource,
    discover_recording_sources,
    load_cached_intervals,
    load_cached_raw,
    load_raw_auto,
)
from exp4_channel_qc import select_channels_by_raw_std
from exp4_fft_qc import variance_reject_mask
from exp4_fft_qc import count_usable_bins, usable_bin_indices


PHASE_START_CODES = {
    106: "pre_probe",
    102: "adapt",
    100: "post_probe",
}

PHASE_END_CODES = {
    107: "pre_probe",
    103: "adapt",
    101: "post_probe",
}

PHASE_EVENT_ID = {
    "pre_probe": 1,
    "adapt": 2,
    "post_probe": 3,
}


@dataclass
class TriggerEvent:
    time_s: float
    sample_raw: int
    code: int


@dataclass
class PhaseInterval:
    phase: str
    start_sample: int
    end_sample: int
    start_time_s: float
    end_time_s: float
    duration_s: float
    condition_code: Optional[int]
    condition_contrast: Optional[float]
    trial_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp4 luminance SSVEP pipeline")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_RAW_DATA_ROOT,
        help="Directory containing participant folders with .cnt/.trg files",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help="Directory containing cached 200 Hz FIF/interval files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eeg/outputs_exp4_ssvep"),
        help="Output directory for FIF/CSV products",
    )
    parser.add_argument(
        "--stim-freq",
        type=float,
        default=5.0,
        help="Fundamental frequency used to derive the 2F target",
    )
    parser.add_argument(
        "--bin-seconds",
        type=float,
        default=1.0,
        help="Bin duration in seconds for FFT analysis",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="If > 0, process only the first N recordings (smoke test mode)",
    )
    parser.add_argument(
        "--skip-fif",
        action="store_true",
        help="If set, skip saving FIF files and only write CSV outputs",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of recordings to process in parallel (default: 1)",
    )
    parser.add_argument(
        "--eeg-channels",
        type=str,
        default="",
        help="Comma-separated EEG channels to keep (case-insensitive), e.g. O1,O2,Oz",
    )
    parser.add_argument(
        "--apply-car",
        action="store_true",
        help="Apply common average reference before extracting epochs/bins",
    )
    parser.add_argument(
        "--variance-z-threshold",
        type=float,
        default=3.5,
        help="Reject 1 s bins with outlying log-variance using a robust z-score threshold",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore cached FIF/interval files and re-read ANT CNT data",
    )
    parser.add_argument(
        "--channel-std-min-ratio",
        type=float,
        default=0.1,
        help="Drop selected channels whose raw std is below this fraction of the median positive raw std before CAR",
    )
    parser.add_argument(
        "--channel-std-max-ratio",
        type=float,
        default=5.0,
        help="Drop selected channels whose raw std is above this multiple of the median positive raw std before CAR",
    )
    parser.add_argument(
        "--no-channel-qc",
        action="store_true",
        help="Disable pre-CAR channel-level QC on selected channels",
    )
    return parser.parse_args()


def discover_recordings(data_root: Path) -> List[tuple[Path, Path]]:
    cnt_files = sorted(data_root.glob("**/*.cnt"))
    pairs: List[tuple[Path, Path]] = []
    for cnt_file in cnt_files:
        trg_file = cnt_file.with_suffix(".trg")
        if trg_file.exists():
            pairs.append((cnt_file, trg_file))
    return pairs


def load_triggers(trg_path: Path) -> List[TriggerEvent]:
    events: List[TriggerEvent] = []
    with trg_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter=" ")
        for row in reader:
            fields = [x for x in row if x]
            if len(fields) < 3:
                continue
            try:
                time_s = float(fields[0])
                sample_raw = int(float(fields[1]))
                code = int(fields[2])
            except ValueError:
                continue
            events.append(TriggerEvent(time_s=time_s, sample_raw=sample_raw, code=code))
    return events


def build_intervals(
    events: List[TriggerEvent],
    sfreq: float,
    n_samples: int,
    cond_map: Dict[int, float],
) -> List[PhaseInterval]:
    intervals: List[PhaseInterval] = []
    open_intervals: Dict[str, tuple[int, float, Optional[int], Optional[float]]] = {}
    last_condition_code: Optional[int] = None
    trial_index = 0

    def event_sample(ev: TriggerEvent) -> int:
        # In these ANT exports, the .trg second column can use a different
        # clock domain than Raw sample indices. Prefer raw sample column only
        # if it is in range; otherwise derive from event time.
        if 0 <= ev.sample_raw < n_samples:
            return ev.sample_raw
        return int(round(ev.time_s * sfreq))

    for ev in events:
        code = ev.code
        if code in cond_map:
            last_condition_code = code

        if code in PHASE_START_CODES:
            phase = PHASE_START_CODES[code]
            start_sample = int(np.clip(event_sample(ev), 0, n_samples - 1))
            open_intervals[phase] = (
                start_sample,
                ev.time_s,
                last_condition_code,
                cond_map.get(last_condition_code) if last_condition_code is not None else None,
            )
            if phase == "pre_probe":
                trial_index += 1

        elif code in PHASE_END_CODES:
            phase = PHASE_END_CODES[code]
            if phase not in open_intervals:
                continue
            start_sample, start_time_s, cond_code, cond_contrast = open_intervals.pop(phase)
            end_sample = int(np.clip(event_sample(ev), start_sample + 1, n_samples))
            duration_s = max(0.0, (end_sample - start_sample) / sfreq)
            if duration_s <= 0:
                continue
            intervals.append(
                PhaseInterval(
                    phase=phase,
                    start_sample=start_sample,
                    end_sample=end_sample,
                    start_time_s=start_time_s,
                    end_time_s=ev.time_s,
                    duration_s=duration_s,
                    condition_code=cond_code,
                    condition_contrast=cond_contrast,
                    trial_index=trial_index,
                )
            )

    return intervals


def intervals_to_annotations(intervals: List[PhaseInterval], sfreq: float) -> mne.Annotations:
    onsets = []
    durations = []
    descriptions = []
    for iv in intervals:
        onsets.append(iv.start_sample / sfreq)
        durations.append((iv.end_sample - iv.start_sample) / sfreq)
        if iv.condition_code is None:
            descriptions.append(iv.phase)
        else:
            descriptions.append(f"{iv.phase}/c{iv.condition_code}")
    return mne.Annotations(onset=onsets, duration=durations, description=descriptions)


def make_phase_epochs(
    raw: mne.io.BaseRaw,
    intervals: List[PhaseInterval],
    phase: str,
    recording_id: str,
) -> Optional[mne.EpochsArray]:
    phase_intervals = [iv for iv in intervals if iv.phase == phase]
    if not phase_intervals:
        return None

    picks = mne.pick_types(raw.info, eeg=True, meg=False, eog=False, ecg=False, stim=False, exclude="bads")
    if len(picks) == 0:
        return None

    lengths = [iv.end_sample - iv.start_sample for iv in phase_intervals]
    min_len = int(min(lengths))
    if min_len <= 1:
        return None

    data = np.stack(
        [raw.get_data(picks=picks, start=iv.start_sample, stop=iv.start_sample + min_len) for iv in phase_intervals],
        axis=0,
    )

    events = np.column_stack(
        [
            np.arange(len(phase_intervals), dtype=int),
            np.zeros(len(phase_intervals), dtype=int),
            np.full(len(phase_intervals), PHASE_EVENT_ID[phase], dtype=int),
        ]
    )

    metadata = pd.DataFrame(
        {
            "recording_id": recording_id,
            "phase": phase,
            "trial_index": [iv.trial_index for iv in phase_intervals],
            "condition_code": [iv.condition_code for iv in phase_intervals],
            "condition_contrast": [iv.condition_contrast for iv in phase_intervals],
            "duration_s_original": [iv.duration_s for iv in phase_intervals],
            "duration_s_trimmed": [min_len / raw.info["sfreq"]] * len(phase_intervals),
        }
    )

    info = mne.pick_info(raw.info, picks)
    return mne.EpochsArray(
        data=data,
        info=info,
        events=events,
        event_id={phase: PHASE_EVENT_ID[phase]},
        tmin=0.0,
        metadata=metadata,
        verbose=False,
    )


def make_1s_bins(
    raw: mne.io.BaseRaw,
    intervals: List[PhaseInterval],
    recording_id: str,
    bin_seconds: float,
    variance_z_threshold: float,
) -> Optional[mne.EpochsArray]:
    picks = mne.pick_types(raw.info, eeg=True, meg=False, eog=False, ecg=False, stim=False, exclude="bads")
    if len(picks) == 0:
        return None

    sfreq = raw.info["sfreq"]
    bin_len = int(round(bin_seconds * sfreq))
    if bin_len <= 1:
        raise ValueError("bin_seconds is too small for the sampling rate")

    all_segments = []
    rows = []
    for iv in intervals:
        length = iv.end_sample - iv.start_sample
        n_bins = length // bin_len
        for b in usable_bin_indices(n_bins):
            s0 = iv.start_sample + b * bin_len
            s1 = s0 + bin_len
            seg = raw.get_data(picks=picks, start=s0, stop=s1)
            all_segments.append(seg)
            rows.append(
                {
                    "recording_id": recording_id,
                    "phase": iv.phase,
                    "trial_index": iv.trial_index,
                    "condition_code": iv.condition_code,
                    "condition_contrast": iv.condition_contrast,
                    "bin_index_within_interval": b,
                    "bin_start_sample": s0,
                    "bin_end_sample": s1,
                    "bin_start_time_s": s0 / sfreq,
                }
            )

    if not all_segments:
        return None

    data = np.stack(all_segments, axis=0)
    keep_mask, pooled_var = variance_reject_mask(data, z_threshold=variance_z_threshold)
    if not np.any(keep_mask):
        return None

    data = data[keep_mask]
    rows = [row for row, keep in zip(rows, keep_mask) if keep]
    pooled_var = pooled_var[keep_mask]
    for row, var in zip(rows, pooled_var):
        row["bin_variance"] = float(var)

    event_codes = np.array([PHASE_EVENT_ID[row["phase"]] for row in rows], dtype=int)
    events = np.column_stack(
        [
            np.arange(len(rows), dtype=int),
            np.zeros(len(rows), dtype=int),
            event_codes,
        ]
    )

    metadata = pd.DataFrame(rows)
    info = mne.pick_info(raw.info, picks)
    return mne.EpochsArray(
        data=data,
        info=info,
        events=events,
        event_id=PHASE_EVENT_ID,
        tmin=0.0,
        metadata=metadata,
        verbose=False,
    )


def fft_features_for_bins(
    bins: mne.EpochsArray,
    stim_freq: float,
) -> pd.DataFrame:
    data = bins.get_data(copy=True)
    sfreq = bins.info["sfreq"]
    n_epochs, n_channels, n_times = data.shape

    data = data - data.mean(axis=-1, keepdims=True)
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    fft_vals = np.fft.rfft(data, axis=-1)
    amps = (2.0 / max(n_times, 1)) * np.abs(fft_vals)

    f2 = 2.0 * stim_freq
    idx2 = int(np.argmin(np.abs(freqs - f2)))

    ch_names = bins.ch_names
    md = bins.metadata.reset_index(drop=True)

    rows = []
    for e in range(n_epochs):
        base = md.iloc[e].to_dict()
        for c, ch_name in enumerate(ch_names):
            row = dict(base)
            row.update(
                {
                    "channel": ch_name,
                    "harmonic": "2F",
                    "target_freq_hz": f2,
                    "fft_bin_freq_hz": float(freqs[idx2]),
                    "amplitude": float(amps[e, c, idx2]),
                }
            )
            rows.append(row)

    return pd.DataFrame(rows)


def process_recording(
    source: RecordingSource,
    out_dir: Path,
    stim_freq: float,
    bin_seconds: float,
    skip_fif: bool,
    eeg_channels: Optional[List[str]],
    apply_car: bool,
    variance_z_threshold: float,
    use_cache: bool,
    channel_std_min_ratio: float,
    channel_std_max_ratio: float,
    use_channel_qc: bool,
) -> dict:
    recording_id = source.recording_id
    print(f"\nProcessing {recording_id}")

    cond_map = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.60, 6: 0.80}
    if use_cache and source.raw_fif and source.intervals_csv:
        raw = load_cached_raw(source.raw_fif)
        loader_name = "cached_fif"
        trigger_events = []
        intervals = load_cached_intervals(source.intervals_csv)
    else:
        if source.cnt_path is None or source.trg_path is None:
            raise RuntimeError(f"No raw or cached input available for {recording_id}")
        raw, loader_name = load_raw_auto(source.cnt_path)
        sfreq = float(raw.info["sfreq"])
        n_samples = raw.n_times
        trigger_events = load_triggers(source.trg_path)
        intervals = build_intervals(trigger_events, sfreq, n_samples, cond_map)

    print(f"Loaded with {loader_name}")
    sfreq = float(raw.info["sfreq"])

    selected_channels: Optional[List[str]] = None
    channel_qc_dropped = ""
    channel_qc_fallback_used = False
    channel_qc_median_positive_std = np.nan
    if eeg_channels:
        # Resolve user names case-insensitively against channel names in this file.
        name_map = {ch.lower(): ch for ch in raw.ch_names}
        selected_channels = [name_map[ch.lower()] for ch in eeg_channels if ch.lower() in name_map]
        if len(selected_channels) == 0:
            raise RuntimeError(
                f"None of requested channels found in {recording_id}: {eeg_channels}"
            )
        if use_channel_qc:
            qc = select_channels_by_raw_std(
                raw,
                selected_channels,
                min_ratio=channel_std_min_ratio,
                max_ratio=channel_std_max_ratio,
                min_channels=2,
            )
            selected_channels = qc.kept_channels
            channel_qc_dropped = ",".join(qc.dropped_channels)
            channel_qc_fallback_used = qc.fallback_used
            channel_qc_median_positive_std = qc.median_positive_std
        if len(selected_channels) < 2:
            raise RuntimeError(f"Fewer than two usable channels remain after channel QC in {recording_id}")
        raw.pick(selected_channels)

    if apply_car:
        raw.set_eeg_reference("average", projection=False, verbose=False)

    interval_df = pd.DataFrame([iv.__dict__ for iv in intervals])
    interval_csv = out_dir / f"{recording_id}_intervals.csv"
    interval_df.to_csv(interval_csv, index=False)

    annotations = intervals_to_annotations(intervals, sfreq)
    raw.set_annotations(annotations)

    if not skip_fif:
        raw_fif = out_dir / f"{recording_id}_annotated_raw.fif"
        raw.save(raw_fif, overwrite=True, verbose=False)

    bin_len = int(round(bin_seconds * sfreq))
    if bin_len <= 1:
        n_bins_candidate = 0
        n_bins_after_onset = 0
    else:
        n_bins_candidate = sum((iv.end_sample - iv.start_sample) // bin_len for iv in intervals)
        n_bins_after_onset = sum(count_usable_bins((iv.end_sample - iv.start_sample) // bin_len) for iv in intervals)
    n_bins_dropped_onset = max(n_bins_candidate - n_bins_after_onset, 0)

    phase_counts = {}
    for phase in PHASE_EVENT_ID:
        phase_epochs = make_phase_epochs(raw, intervals, phase, recording_id)
        n_phase = 0 if phase_epochs is None else len(phase_epochs)
        phase_counts[phase] = n_phase
        if phase_epochs is not None and not skip_fif:
            phase_path = out_dir / f"{recording_id}_{phase}-epo.fif"
            phase_epochs.save(phase_path, overwrite=True, verbose=False)

    bins = make_1s_bins(
        raw,
        intervals,
        recording_id,
        bin_seconds=bin_seconds,
        variance_z_threshold=variance_z_threshold,
    )
    if bins is None:
        fft_df = pd.DataFrame()
        n_bins = 0
    else:
        n_bins = len(bins)
        if not skip_fif:
            bins_path = out_dir / f"{recording_id}_bins1s-epo.fif"
            bins.save(bins_path, overwrite=True, verbose=False)
        fft_df = fft_features_for_bins(bins, stim_freq=stim_freq)

    fft_csv = out_dir / f"{recording_id}_fft_1s_bins.csv"
    fft_df.to_csv(fft_csv, index=False)

    return {
        "recording_id": recording_id,
        "status": "ok",
        "loader": loader_name,
        "selected_channels": ",".join(raw.ch_names),
        "n_channels": len(raw.ch_names),
        "apply_car": bool(apply_car),
        "channel_qc_applied": bool(use_channel_qc and eeg_channels),
        "channel_qc_dropped": channel_qc_dropped,
        "channel_qc_fallback_used": bool(channel_qc_fallback_used),
        "channel_qc_median_positive_std": channel_qc_median_positive_std,
        "n_trigger_events": len(trigger_events),
        "n_intervals": len(intervals),
        "n_bins_candidate": n_bins_candidate,
        "n_bins_dropped_onset": n_bins_dropped_onset,
        "n_bins_1s": n_bins,
        "n_bins_dropped_variance": max(n_bins_after_onset - n_bins, 0),
        "n_pre_probe_epochs": phase_counts.get("pre_probe", 0),
        "n_adapt_epochs": phase_counts.get("adapt", 0),
        "n_post_probe_epochs": phase_counts.get("post_probe", 0),
    }


def process_recording_task(task: tuple) -> dict:
    (
        source,
        out_dir,
        stim_freq,
        bin_seconds,
        skip_fif,
        eeg_channels,
        apply_car,
        variance_z_threshold,
        use_cache,
        channel_std_min_ratio,
        channel_std_max_ratio,
        use_channel_qc,
    ) = task
    try:
        return process_recording(
            source=source,
            out_dir=Path(out_dir),
            stim_freq=stim_freq,
            bin_seconds=bin_seconds,
            skip_fif=skip_fif,
            eeg_channels=eeg_channels,
            apply_car=apply_car,
            variance_z_threshold=variance_z_threshold,
            use_cache=use_cache,
            channel_std_min_ratio=channel_std_min_ratio,
            channel_std_max_ratio=channel_std_max_ratio,
            use_channel_qc=use_channel_qc,
        )
    except Exception as exc:
        return {
            "recording_id": source.recording_id,
            "status": "failed",
            "loader": "n/a",
            "selected_channels": "",
            "n_channels": 0,
            "apply_car": bool(apply_car),
            "channel_qc_applied": bool(use_channel_qc and eeg_channels),
            "error": str(exc),
        }


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    eeg_channels = None
    if args.eeg_channels.strip():
        eeg_channels = [x.strip() for x in args.eeg_channels.split(",") if x.strip()]

    sources = discover_recording_sources(args.data_root, args.cache_root)
    if args.max_files > 0:
        sources = sources[: args.max_files]

    if not sources:
        raise SystemExit(f"No recordings found under raw root {args.data_root} or cache root {args.cache_root}")

    tasks = [
        (
            source,
            str(out_dir),
            args.stim_freq,
            args.bin_seconds,
            args.skip_fif,
            eeg_channels,
            args.apply_car,
            args.variance_z_threshold,
            not args.no_cache,
            args.channel_std_min_ratio,
            args.channel_std_max_ratio,
            not args.no_channel_qc,
        )
        for source in sources
    ]

    summaries = []
    n_jobs = max(1, int(args.n_jobs))
    if n_jobs == 1:
        for task in tasks:
            summaries.append(process_recording_task(task))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(process_recording_task, task) for task in tasks]
            for fut in as_completed(futures):
                summaries.append(fut.result())

    # Stable ordering in outputs.
    summaries = sorted(summaries, key=lambda x: x.get("recording_id", ""))

    summary_df = pd.DataFrame(summaries)
    summary_path = out_dir / "pipeline_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nDone. Wrote summary: {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
