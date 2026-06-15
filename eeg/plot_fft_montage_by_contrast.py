#!/usr/bin/env python3
"""Create a montage of grand-average FFT bar plots by contrast condition.

Method:
- O1/O2/Oz channels only.
- Common average reference (CAR).
- Probe intervals only (pre + post combined).
- Within-subject coherent averaging in complex domain.
- Across-subject averaging in magnitude domain.

Output:
- grand_average_fft_montage_by_contrast.png
- grand_average_fft_montage_by_contrast.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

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


COND_MAP = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.60, 6: 0.80}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FFT montage by contrast")
    p.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_RAW_DATA_ROOT,
    )
    p.add_argument(
        "--cache-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help="Directory containing cached 200 Hz FIF/interval files",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eeg/outputs_exp4_occipital_car"),
    )
    p.add_argument(
        "--phases",
        type=str,
        default="pre_probe,post_probe",
        help="Comma-separated phases to analyze: pre_probe, adapt, post_probe",
    )
    p.add_argument(
        "--output-stem",
        type=str,
        default="grand_average_fft_montage_by_contrast",
        help="Output filename stem written under --output-dir",
    )
    p.add_argument(
        "--title",
        type=str,
        default="",
        help="Optional plot title override",
    )
    p.add_argument("--stim-freq", type=float, default=5.0, help="Fundamental frequency used to derive 2F")
    p.add_argument("--bin-seconds", type=float, default=1.0)
    p.add_argument("--max-freq", type=float, default=30.0)
    p.add_argument(
        "--variance-z-threshold",
        type=float,
        default=3.5,
        help="Reject 1 s bins with outlying log-variance using a robust z-score threshold",
    )
    p.add_argument(
        "--channel-std-min-ratio",
        type=float,
        default=0.1,
        help="Drop occipital channels whose raw std is below this fraction of the median positive raw std before CAR",
    )
    p.add_argument(
        "--channel-std-max-ratio",
        type=float,
        default=5.0,
        help="Drop occipital channels whose raw std is above this multiple of the median positive raw std before CAR",
    )
    p.add_argument("--no-channel-qc", action="store_true", help="Disable pre-CAR occipital channel QC")
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--no-cache", action="store_true", help="Ignore cached FIF files and re-read ANT CNT data")
    return p.parse_args()


def per_recording_contrast_spectra(task: Tuple[RecordingSource, float, float, float, float, tuple[str, ...], bool, float, float, bool]):
    source, stim_freq, bin_seconds, max_freq, variance_z_threshold, phases, use_cache, channel_std_min_ratio, channel_std_max_ratio, use_channel_qc = task
    rid = source.recording_id

    if use_cache and source.raw_fif and source.intervals_csv:
        raw = load_cached_raw(source.raw_fif)
        intervals = load_cached_intervals(source.intervals_csv)
    else:
        if source.cnt_path is None or source.trg_path is None:
            return rid, {}
        raw, _ = load_raw_auto(source.cnt_path)
        sfreq = float(raw.info["sfreq"])
        n_samples = raw.n_times
        trig = load_triggers(source.trg_path)
        intervals = build_intervals(trig, sfreq, n_samples, COND_MAP)

    name_map = {ch.lower(): ch for ch in raw.ch_names}
    wanted = [name_map[ch] for ch in ["o1", "o2", "oz"] if ch in name_map]
    if len(wanted) < 2:
        return rid, {}
    if use_channel_qc:
        wanted = select_channels_by_raw_std(
            raw,
            wanted,
            min_ratio=channel_std_min_ratio,
            max_ratio=channel_std_max_ratio,
            min_channels=2,
        ).kept_channels
    if len(wanted) < 2:
        return rid, {}

    raw.pick(wanted)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    phase_set = set(phases)
    intervals = [iv for iv in intervals if iv.phase in phase_set and iv.condition_code in COND_MAP]

    sfreq = float(raw.info["sfreq"])
    bin_len = int(round(bin_seconds * sfreq))
    if bin_len <= 1:
        return rid, {}

    all_seg = []
    all_contrast = []
    for iv in intervals:
        contrast = float(COND_MAP[int(iv.condition_code)])
        length = iv.end_sample - iv.start_sample
        n_bins = length // bin_len
        for b in usable_bin_indices(n_bins):
            s0 = iv.start_sample + b * bin_len
            s1 = s0 + bin_len
            seg = raw.get_data(start=s0, stop=s1)
            if seg.shape[-1] != bin_len:
                continue
            all_seg.append(seg)
            all_contrast.append(contrast)

    if not all_seg:
        return rid, {}

    data = np.stack(all_seg, axis=0)
    keep_mask, _ = variance_reject_mask(data, z_threshold=variance_z_threshold)
    if not np.any(keep_mask):
        return rid, {}

    segs: Dict[Tuple[float, int], List[np.ndarray]] = {}
    for seg, contrast in zip(data[keep_mask], [c for c, keep in zip(all_contrast, keep_mask) if keep]):
        for ch_idx in range(seg.shape[0]):
            segs.setdefault((contrast, ch_idx), []).append(seg[ch_idx])

    freqs = np.fft.rfftfreq(bin_len, d=1.0 / sfreq)
    keep = freqs <= max_freq
    freqs = freqs[keep]

    scale = 2.0 / max(bin_len, 1)

    # coherent within-subject (complex mean over bins), then magnitude,
    # then average across occipital channels.
    by_contrast: Dict[float, List[np.ndarray]] = {}
    for (contrast, ch_idx), arr_list in segs.items():
        arr = np.stack(arr_list, axis=0)
        arr = arr - arr.mean(axis=-1, keepdims=True)
        fft_vals = np.fft.rfft(arr, axis=-1)
        coh = scale * fft_vals.mean(axis=0)
        amp = np.abs(coh)[keep]
        by_contrast.setdefault(contrast, []).append(amp)

    rec_spectra: Dict[float, np.ndarray] = {}
    for contrast, ch_amps in by_contrast.items():
        rec_spectra[contrast] = np.mean(np.stack(ch_amps, axis=0), axis=0)

    return rid, {"freqs": freqs, "spectra": rec_spectra}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    phases = parse_phases_arg(args.phases)

    sources = discover_recording_sources(args.data_root, args.cache_root)
    tasks = [
        (
            source,
            args.stim_freq,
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

    results = []
    if args.n_jobs <= 1:
        for t in tasks:
            results.append(per_recording_contrast_spectra(t))
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(per_recording_contrast_spectra, t) for t in tasks]
            for fut in as_completed(futures):
                results.append(fut.result())

    valid = [(rid, d) for rid, d in results if d and "freqs" in d and len(d.get("spectra", {})) > 0]
    if not valid:
        raise SystemExit("No valid spectra available")

    freqs = valid[0][1]["freqs"]
    contrasts = sorted(COND_MAP.values())

    # Collect per-contrast recording spectra, then average magnitude across recordings.
    grand: Dict[float, np.ndarray] = {}
    n_per_contrast: Dict[float, int] = {}
    for c in contrasts:
        c_specs = []
        for rid, d in valid:
            if c in d["spectra"]:
                c_specs.append(d["spectra"][c])
        if c_specs:
            grand[c] = np.mean(np.stack(c_specs, axis=0), axis=0)
            n_per_contrast[c] = len(c_specs)

    # Save long-form csv.
    rows = []
    for c, spec in grand.items():
        for f, a in zip(freqs, spec):
            rows.append(
                {
                    "condition_contrast": c,
                    "freq_hz": float(f),
                    "amplitude": float(a),
                    "n_recordings": n_per_contrast.get(c, 0),
                }
            )
    csv_path = args.output_dir / f"{args.output_stem}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Montage plot: 2x3 panels for 6 contrasts.
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
    axes = axes.ravel()

    if len(freqs) > 1:
        bw = float(np.median(np.diff(freqs))) * 0.9
    else:
        bw = 0.9

    f2 = 2.0 * args.stim_freq

    for i, c in enumerate(contrasts):
        ax = axes[i]
        spec = grand.get(c)
        if spec is None:
            ax.set_title(f"contrast {c:g} (no data)")
            ax.axis("off")
            continue

        ax.bar(freqs, spec, width=bw, color="#1f77b4", alpha=0.85)
        ax.axvline(f2, color="red", linestyle="--", linewidth=1)
        ax.set_title(f"contrast {c:g} (n={n_per_contrast.get(c,0)})")
        ax.grid(axis="y", alpha=0.2)

    for ax in axes[3:]:
        ax.set_xlabel("Frequency (Hz)")
    for ax in [axes[0], axes[3]]:
        ax.set_ylabel("Amplitude (a.u.)")

    fig.suptitle(args.title.strip() or f"Exp4 FFT montage by contrast ({phase_list_label(phases)})")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    png_path = args.output_dir / f"{args.output_stem}.png"
    fig.savefig(png_path, dpi=180)

    print(f"Saved plot: {png_path}")
    print(f"Saved csv: {csv_path}")
    print(f"Used recordings: {len(valid)} / {len(tasks)}")


if __name__ == "__main__":
    main()
