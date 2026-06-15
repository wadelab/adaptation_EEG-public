#!/usr/bin/env python3
"""Coherent pre/post contrast analysis for exp4 SSVEP.

Method:
- Within each recording: coherent average in complex FFT domain within each
  (phase, contrast, channel), then magnitude at 2F.
- Across recordings: average magnitudes (and SEM).

Outputs:
- coherent_pre_post_recording_level.csv
- coherent_pre_post_summary.csv
- coherent_pre_post_contrast_bars.png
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
from exp4_phase_utils import parse_phases_arg, phase_label, phase_list_label


COND_MAP = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.60, 6: 0.80}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Coherent pre/post contrast analysis")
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
        "--output-prefix",
        type=str,
        default="coherent_pre_post",
        help="Prefix for output files written to --output-dir",
    )
    p.add_argument(
        "--title",
        type=str,
        default="",
        help="Optional plot title override",
    )
    p.add_argument("--stim-freq", type=float, default=5.0)
    p.add_argument("--bin-seconds", type=float, default=1.0)
    p.add_argument(
        "--variance-z-threshold",
        type=float,
        default=3.5,
        help="Reject 1 s bins with outlying log-variance using a robust z-score threshold",
    )
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--no-cache", action="store_true", help="Ignore cached FIF files and re-read ANT CNT data")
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
    return p.parse_args()


def per_recording_rows(task: Tuple[RecordingSource, float, float, float, tuple[str, ...], bool, float, float, bool]) -> List[dict]:
    source, stim_freq, bin_seconds, variance_z_threshold, phases, use_cache, channel_std_min_ratio, channel_std_max_ratio, use_channel_qc = task
    rid = source.recording_id

    if use_cache and source.raw_fif and source.intervals_csv:
        raw = load_cached_raw(source.raw_fif)
        intervals = load_cached_intervals(source.intervals_csv)
    else:
        if source.cnt_path is None or source.trg_path is None:
            return []
        raw, _ = load_raw_auto(source.cnt_path)
        sfreq = float(raw.info["sfreq"])
        n_samples = raw.n_times
        trig = load_triggers(source.trg_path)
        intervals = build_intervals(trig, sfreq, n_samples, COND_MAP)

    name_map = {ch.lower(): ch for ch in raw.ch_names}
    wanted = [name_map[ch] for ch in ["o1", "o2", "oz"] if ch in name_map]
    if len(wanted) < 2:
        return []
    if use_channel_qc:
        wanted = select_channels_by_raw_std(
            raw,
            wanted,
            min_ratio=channel_std_min_ratio,
            max_ratio=channel_std_max_ratio,
            min_channels=2,
        ).kept_channels
    if len(wanted) < 2:
        return []
    raw.pick(wanted)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    phase_set = set(phases)
    intervals = [iv for iv in intervals if iv.phase in phase_set and iv.condition_code in COND_MAP]

    sfreq = float(raw.info["sfreq"])
    bin_len = int(round(bin_seconds * sfreq))
    if bin_len <= 1:
        return []

    # Collect full bins, reject variance outliers, then split by phase/contrast/channel.
    all_seg = []
    all_meta = []
    for iv in intervals:
        length = iv.end_sample - iv.start_sample
        n_bins = length // bin_len
        if n_bins <= 0:
            continue
        contrast = float(COND_MAP[int(iv.condition_code)])
        for b in usable_bin_indices(n_bins):
            s0 = iv.start_sample + b * bin_len
            s1 = s0 + bin_len
            seg = raw.get_data(start=s0, stop=s1)  # ch x time
            if seg.shape[-1] != bin_len:
                continue
            all_seg.append(seg)
            all_meta.append((iv.phase, contrast))

    rows = []
    if not all_seg:
        return rows

    data = np.stack(all_seg, axis=0)
    keep_mask, _ = variance_reject_mask(data, z_threshold=variance_z_threshold)
    if not np.any(keep_mask):
        return rows

    kept_data = data[keep_mask]
    kept_meta = [meta for meta, keep in zip(all_meta, keep_mask) if keep]
    bins: Dict[Tuple[str, float, int], List[np.ndarray]] = {}
    for seg, (phase, contrast) in zip(kept_data, kept_meta):
        for ch_idx in range(seg.shape[0]):
            key = (phase, contrast, ch_idx)
            bins.setdefault(key, []).append(seg[ch_idx])

    freqs = np.fft.rfftfreq(bin_len, d=1.0 / sfreq)
    i2 = int(np.argmin(np.abs(freqs - 2.0 * stim_freq)))
    scale = 2.0 / max(bin_len, 1)

    # coherent within recording: complex mean over bins, then magnitude
    channel_level = []
    for (phase, contrast, ch_idx), seg_list in bins.items():
        arr = np.stack(seg_list, axis=0)  # n_bins x n_times
        arr = arr - arr.mean(axis=-1, keepdims=True)
        fft_vals = np.fft.rfft(arr, axis=-1)
        coh = scale * fft_vals.mean(axis=0)  # complex over frequency
        channel_level.append(
            {
                "recording_id": rid,
                "phase": phase,
                "condition_contrast": contrast,
                "channel": raw.ch_names[ch_idx],
                "amp_2F": float(np.abs(coh[i2])),
            }
        )

    if not channel_level:
        return rows

    ch_df = pd.DataFrame(channel_level)
    rec = (
        ch_df.groupby(["recording_id", "phase", "condition_contrast"], as_index=False)
        .agg(amplitude_2F=("amp_2F", "mean"))
    )

    rows.extend(rec.to_dict("records"))
    return rows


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
            args.variance_z_threshold,
            tuple(phases),
            not args.no_cache,
            args.channel_std_min_ratio,
            args.channel_std_max_ratio,
            not args.no_channel_qc,
        )
        for source in sources
    ]

    all_rows: List[dict] = []
    if args.n_jobs <= 1:
        for task in tasks:
            all_rows.extend(per_recording_rows(task))
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(per_recording_rows, task) for task in tasks]
            for fut in as_completed(futures):
                all_rows.extend(fut.result())

    if not all_rows:
        raise SystemExit("No coherent rows generated")

    rec_df = pd.DataFrame(all_rows)
    rec_path = args.output_dir / f"{args.output_prefix}_recording_level.csv"
    rec_df.to_csv(rec_path, index=False)

    summary = (
        rec_df.groupby(["phase", "condition_contrast"], as_index=False)
        .agg(mean_amp_2F=("amplitude_2F", "mean"), sd_amp_2F=("amplitude_2F", "std"), n=("amplitude_2F", "count"))
    )
    summary["sem_amp_2F"] = summary["sd_amp_2F"] / np.sqrt(summary["n"].clip(lower=1))
    summary = summary.sort_values(["condition_contrast", "phase"])

    sum_path = args.output_dir / f"{args.output_prefix}_summary.csv"
    summary.to_csv(sum_path, index=False)

    # Grouped bar plot (2F only), with one bar series per selected phase.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    contrasts = sorted(summary["condition_contrast"].unique())
    x = np.arange(len(contrasts))
    width = 0.8 / max(len(phases), 1)
    phase_colors = {"pre_probe": "#1f77b4", "adapt": "#2ca02c", "post_probe": "#d62728"}

    for idx, phase in enumerate(phases):
        sdf = summary[summary["phase"] == phase].set_index("condition_contrast").reindex(contrasts)
        offset = (idx - (len(phases) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            sdf["mean_amp_2F"].to_numpy(),
            width,
            yerr=sdf["sem_amp_2F"].fillna(0).to_numpy(),
            capsize=3,
            color=phase_colors.get(phase, "#7f7f7f"),
            alpha=0.85,
            label=phase_label(phase),
        )

    plot_title = args.title.strip() or f"2F coherent amplitude: {phase_list_label(phases)}"
    ax.set_title(plot_title)
    ax.set_xlabel("Probe contrast")
    ax.set_ylabel("Amplitude (a.u.)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" for c in contrasts])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    fig.suptitle(f"Exp4 coherent 2F amplitudes (O1/O2/Oz, CAR; {phase_list_label(phases)})")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = args.output_dir / f"{args.output_prefix}_contrast_bars.png"
    fig.savefig(fig_path, dpi=180)

    print(f"Saved: {rec_path}")
    print(f"Saved: {sum_path}")
    print(f"Saved: {fig_path}")
    print(f"n_recordings_used: {rec_df['recording_id'].nunique()}")


if __name__ == "__main__":
    main()
