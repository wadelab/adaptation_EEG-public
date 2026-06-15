#!/usr/bin/env python3
"""Plot grand-average FFT for exp4 occipital probe data.

- Uses O1, O2, Oz channels.
- Applies common average reference.
- Uses 1-second bins from pre- and post-adapt probe intervals.
- Computes coherent (complex-domain) within-subject FFT averages and marks
    2F (10 Hz).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp4_ssvep_pipeline import build_intervals, load_triggers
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
from exp4_fft_qc import usable_bin_indices, variance_reject_mask
from exp4_phase_utils import parse_phases_arg, phase_list_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grand-average occipital FFT plot")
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
        default=Path("eeg/outputs_exp4_occipital_car"),
        help="Output directory",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default="pre_probe,post_probe",
        help="Comma-separated phases to analyze: pre_probe, adapt, post_probe",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="grand_average_fft_occipital_car",
        help="Output filename stem written under --output-dir",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="",
        help="Optional plot title override",
    )
    parser.add_argument("--stim-freq", type=float, default=5.0, help="Fundamental frequency used to derive 2F")
    parser.add_argument("--bin-seconds", type=float, default=1.0, help="Bin size for FFT")
    parser.add_argument("--max-freq", type=float, default=30.0, help="Maximum frequency shown in plot")
    parser.add_argument(
        "--variance-z-threshold",
        type=float,
        default=3.5,
        help="Reject 1 s bins with outlying log-variance using a robust z-score threshold",
    )
    parser.add_argument(
        "--channel-std-min-ratio",
        type=float,
        default=0.1,
        help="Drop occipital channels whose raw std is below this fraction of the median positive raw std before CAR",
    )
    parser.add_argument(
        "--channel-std-max-ratio",
        type=float,
        default=5.0,
        help="Drop occipital channels whose raw std is above this multiple of the median positive raw std before CAR",
    )
    parser.add_argument("--no-channel-qc", action="store_true", help="Disable pre-CAR occipital channel QC")
    parser.add_argument("--n-jobs", type=int, default=6, help="Parallel workers")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached FIF files and re-read ANT CNT data")
    return parser.parse_args()


def recording_spectrum(task: Tuple[RecordingSource, float, float, float, tuple[str, ...], bool, float, float, bool]) -> Tuple[np.ndarray, np.ndarray, int, str]:
    source, bin_seconds, max_freq, variance_z_threshold, phases, use_cache, channel_std_min_ratio, channel_std_max_ratio, use_channel_qc = task
    recording_id = source.recording_id

    if use_cache and source.raw_fif and source.intervals_csv:
        raw = load_cached_raw(source.raw_fif)
        intervals = load_cached_intervals(source.intervals_csv)
    else:
        if source.cnt_path is None or source.trg_path is None:
            raise RuntimeError(f"No raw or cached data available for {recording_id}")
        raw, _ = load_raw_auto(source.cnt_path)
        sfreq = float(raw.info["sfreq"])
        n_samples = raw.n_times
        trig = load_triggers(source.trg_path)
        cond_map = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.60, 6: 0.80}
        intervals = build_intervals(trig, sfreq, n_samples, cond_map)

    name_map = {ch.lower(): ch for ch in raw.ch_names}
    wanted = [name_map[ch] for ch in ["o1", "o2", "oz"] if ch in name_map]
    if len(wanted) < 2:
        raise RuntimeError(f"Missing occipital channels in {recording_id}: found {wanted}")
    if use_channel_qc:
        wanted = select_channels_by_raw_std(
            raw,
            wanted,
            min_ratio=channel_std_min_ratio,
            max_ratio=channel_std_max_ratio,
            min_channels=2,
        ).kept_channels
    if len(wanted) < 2:
        raise RuntimeError(f"Fewer than two usable occipital channels remain after QC in {recording_id}")

    raw.pick(wanted)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    sfreq = float(raw.info["sfreq"])
    phase_set = set(phases)
    intervals = [iv for iv in intervals if iv.phase in phase_set]

    bin_len = int(round(bin_seconds * sfreq))
    if bin_len <= 1:
        raise RuntimeError("Invalid bin size")

    all_seg = []
    for iv in intervals:
        length = iv.end_sample - iv.start_sample
        n_bins = length // bin_len
        for b in usable_bin_indices(n_bins):
            s0 = iv.start_sample + b * bin_len
            s1 = s0 + bin_len
            seg = raw.get_data(start=s0, stop=s1)
            if seg.shape[-1] != bin_len:
                continue
            all_seg.append(seg)

    if not all_seg:
        return np.array([]), np.array([]), 0, recording_id

    data = np.stack(all_seg, axis=0)  # n_bins x n_ch x n_times
    keep_mask, _ = variance_reject_mask(data, z_threshold=variance_z_threshold)
    if not np.any(keep_mask):
        return np.array([]), np.array([]), 0, recording_id

    data = data[keep_mask]
    data = data - data.mean(axis=-1, keepdims=True)
    n_times = data.shape[-1]

    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    fft_vals = np.fft.rfft(data, axis=-1)

    # Coherent averaging within subject:
    # 1) keep complex coefficients across bins,
    # 2) average complex values within each channel,
    # 3) convert to magnitude,
    # 4) average magnitudes across occipital channels.
    scale = 2.0 / max(n_times, 1)
    fft_vals = scale * fft_vals
    coh_by_ch = fft_vals.mean(axis=0)  # n_channels x n_freqs (complex)
    avg_amp = np.abs(coh_by_ch).mean(axis=0)
    keep = freqs <= max_freq
    return freqs[keep], avg_amp[keep], data.shape[0], recording_id


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    phases = parse_phases_arg(args.phases)

    sources = discover_recording_sources(args.data_root, args.cache_root)
    tasks = [
        (
            source,
            args.bin_seconds,
            args.max_freq,
            args.variance_z_threshold,
            tuple(phases),
            not args.no_cache,
            args.channel_std_min_ratio,
            args.channel_std_max_ratio,
            not args.no_channel_qc,
        )
        for source in sources
    ]

    results: List[Tuple[np.ndarray, np.ndarray, int, str]] = []
    if args.n_jobs <= 1:
        for t in tasks:
            try:
                results.append(recording_spectrum(t))
            except Exception as exc:
                print(f"Skipping {t[0].recording_id}: {exc}")
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(recording_spectrum, t) for t in tasks]
            for fut in as_completed(futures):
                try:
                    results.append(fut.result())
                except Exception as exc:
                    print(f"Skipping one recording: {exc}")

    valid = [r for r in results if r[2] > 0 and r[0].size > 0]
    if not valid:
        raise SystemExit("No valid spectra found")

    # Cross-subject averaging in magnitude domain.
    freqs = valid[0][0]
    spec_stack = np.stack([r[1] for r in valid], axis=0)
    grand = spec_stack.mean(axis=0)

    f2 = 2.0 * args.stim_freq
    i2 = int(np.argmin(np.abs(freqs - f2)))

    fig, ax = plt.subplots(figsize=(10, 4.8))
    # FFT bins are discrete frequency samples, so display them as bars.
    if len(freqs) > 1:
        bin_w = float(np.median(np.diff(freqs))) * 0.9
    else:
        bin_w = 0.9
    ax.bar(freqs, grand, width=bin_w, color="#1f77b4", alpha=0.85, label="Grand average FFT")

    ax.scatter([freqs[i2]], [grand[i2]], color="red", zorder=6)
    ax.axvline(freqs[i2], color="red", linestyle="--", linewidth=1.3, alpha=0.9)

    ax.text(freqs[i2], grand[i2], f" 2F ({freqs[i2]:.1f} Hz)", color="red", va="bottom")

    ax.set_title(args.title.strip() or f"Exp4 Grand-average FFT ({phase_list_label(phases)})")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (a.u.)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    png_path = args.output_dir / f"{args.output_stem}.png"
    fig.savefig(png_path, dpi=180)

    csv_path = args.output_dir / f"{args.output_stem}.csv"
    pd.DataFrame({"freq_hz": freqs, "amplitude": grand}).to_csv(csv_path, index=False)

    print(f"Saved plot: {png_path}")
    print(f"Saved spectrum: {csv_path}")
    print(f"Used recordings: {len(valid)} / {len(tasks)}")
    print(f"2F amplitude @ {freqs[i2]:.3f} Hz: {grand[i2]:.6e}")


if __name__ == "__main__":
    main()
