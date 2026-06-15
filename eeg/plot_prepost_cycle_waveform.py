#!/usr/bin/env python3
"""Plot phase-aligned one-cycle pre/post SSVEP waveforms.

The waveform is folded over one stimulus cycle after the same basic preprocessing
used by the occipital FFT scripts: O1/O2/Oz selection, optional channel QC,
CAR, onset-bin removal, and robust variance rejection.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import mne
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


COND_MAP = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.60, 6: 0.80}
PRE_PHASE = "pre_probe"
POST_PHASE = "post_probe"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Average one-cycle pre/post occipital SSVEP waveform")
    p.add_argument("--data-root", type=Path, default=DEFAULT_RAW_DATA_ROOT)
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
        "--output-stem",
        type=str,
        default="prepost_1cycle_waveform",
        help="Output filename stem written under --output-dir",
    )
    p.add_argument("--stim-freq", type=float, default=5.0)
    p.add_argument("--bin-seconds", type=float, default=1.0)
    p.add_argument(
        "--variance-z-threshold",
        type=float,
        default=3.5,
        help="Reject 1 s bins with outlying log-variance using a robust z-score threshold",
    )
    p.add_argument(
        "--min-bins-per-phase",
        type=int,
        default=3,
        help="Minimum retained bins required in both pre and post phases",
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
    p.add_argument("--no-phase-align", action="store_true", help="Do not align channel waveforms to pre 2F phase")
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--no-cache", action="store_true", help="Ignore cached FIF files and re-read ANT CNT data")
    return p.parse_args()


def _load_source(source: RecordingSource, use_cache: bool):
    if use_cache and source.raw_fif and source.intervals_csv:
        return load_cached_raw(source.raw_fif), load_cached_intervals(source.intervals_csv)
    if source.cnt_path is None or source.trg_path is None:
        raise RuntimeError("No raw or cached data available")
    raw, _ = load_raw_auto(source.cnt_path)
    sfreq = float(raw.info["sfreq"])
    intervals = build_intervals(load_triggers(source.trg_path), sfreq, raw.n_times, COND_MAP)
    return raw, intervals


def _phase_align_to_pre_2f(pre_wave: np.ndarray, post_wave: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = pre_wave.size
    if n < 5:
        return pre_wave, post_wave
    ref_harmonic = 2
    coeff = np.fft.rfft(pre_wave)[ref_harmonic]
    if not np.isfinite(coeff) or np.abs(coeff) <= np.finfo(float).tiny:
        return pre_wave, post_wave

    shift_samples = np.angle(coeff) * n / (2.0 * np.pi * ref_harmonic)
    freqs = np.arange(np.fft.rfft(pre_wave).size)
    phase_shift = np.exp(-1j * 2.0 * np.pi * freqs * shift_samples / n)

    pre_aligned = np.fft.irfft(np.fft.rfft(pre_wave) * phase_shift, n=n)
    post_aligned = np.fft.irfft(np.fft.rfft(post_wave) * phase_shift, n=n)
    return pre_aligned, post_aligned


def _fold_phase_segments(
    data: np.ndarray,
    cycle_len: int,
) -> np.ndarray:
    n_bins, n_channels, n_times = data.shape
    n_cycles = n_times // cycle_len
    if n_cycles <= 0:
        raise ValueError("Bin is shorter than one stimulus cycle")
    usable_times = n_cycles * cycle_len
    data = data[..., :usable_times]
    data = data - data.mean(axis=-1, keepdims=True)
    folded = data.reshape(n_bins, n_channels, n_cycles, cycle_len)
    return folded.mean(axis=(0, 2))


def per_recording_waveforms(
    task: Tuple[RecordingSource, float, float, float, int, bool, float, float, bool, bool],
) -> dict | None:
    (
        source,
        stim_freq,
        bin_seconds,
        variance_z_threshold,
        min_bins_per_phase,
        use_cache,
        channel_std_min_ratio,
        channel_std_max_ratio,
        use_channel_qc,
        phase_align,
    ) = task
    rid = source.recording_id

    try:
        raw, intervals = _load_source(source, use_cache=use_cache)
    except Exception as exc:
        return {"recording_id": rid, "error": str(exc)}

    name_map = {ch.lower(): ch for ch in raw.ch_names}
    wanted = [name_map[ch] for ch in ["o1", "o2", "oz"] if ch in name_map]
    if len(wanted) < 2:
        return {"recording_id": rid, "error": f"Missing occipital channels: {wanted}"}

    if use_channel_qc:
        qc = select_channels_by_raw_std(
            raw,
            wanted,
            min_ratio=channel_std_min_ratio,
            max_ratio=channel_std_max_ratio,
            min_channels=2,
        )
        wanted = qc.kept_channels
    if len(wanted) < 2:
        return {"recording_id": rid, "error": "Fewer than two usable occipital channels remain"}

    raw.pick(wanted)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    sfreq = float(raw.info["sfreq"])
    bin_len = int(round(bin_seconds * sfreq))
    cycle_len = int(round(sfreq / stim_freq))
    if bin_len <= 1 or cycle_len <= 1:
        return {"recording_id": rid, "error": "Invalid bin or cycle length"}
    if not np.isclose(cycle_len, sfreq / stim_freq, atol=1e-6):
        return {"recording_id": rid, "error": "Stimulus cycle is not an integer number of samples"}

    all_segments = []
    all_phases = []
    for interval in intervals:
        if interval.phase not in {PRE_PHASE, POST_PHASE}:
            continue
        if interval.condition_code not in COND_MAP:
            continue
        n_bins = (interval.end_sample - interval.start_sample) // bin_len
        for bin_index in usable_bin_indices(n_bins):
            start = interval.start_sample + bin_index * bin_len
            stop = start + bin_len
            seg = raw.get_data(start=start, stop=stop)
            if seg.shape[-1] != bin_len:
                continue
            all_segments.append(seg)
            all_phases.append(interval.phase)

    if not all_segments:
        return {"recording_id": rid, "error": "No usable pre/post bins found"}

    data = np.stack(all_segments, axis=0)
    keep_mask, _ = variance_reject_mask(data, z_threshold=variance_z_threshold)
    if not np.any(keep_mask):
        return {"recording_id": rid, "error": "All bins rejected by variance QC"}

    kept_data = data[keep_mask]
    kept_phases = np.asarray([phase for phase, keep in zip(all_phases, keep_mask) if keep])
    by_phase: Dict[str, np.ndarray] = {}
    n_bins_by_phase = {}
    for phase in (PRE_PHASE, POST_PHASE):
        phase_data = kept_data[kept_phases == phase]
        n_bins_by_phase[phase] = int(phase_data.shape[0])
        if phase_data.shape[0] < min_bins_per_phase:
            return {
                "recording_id": rid,
                "error": f"Too few retained {phase} bins: {phase_data.shape[0]}",
                "n_bins_pre": n_bins_by_phase.get(PRE_PHASE, 0),
                "n_bins_post": n_bins_by_phase.get(POST_PHASE, 0),
            }
        by_phase[phase] = _fold_phase_segments(phase_data, cycle_len=cycle_len)

    pre_by_ch = by_phase[PRE_PHASE]
    post_by_ch = by_phase[POST_PHASE]
    aligned_pre = []
    aligned_post = []
    for pre_ch, post_ch in zip(pre_by_ch, post_by_ch):
        if phase_align:
            pre_ch, post_ch = _phase_align_to_pre_2f(pre_ch, post_ch)
        aligned_pre.append(pre_ch)
        aligned_post.append(post_ch)

    rec_pre = np.mean(np.stack(aligned_pre, axis=0), axis=0)
    rec_post = np.mean(np.stack(aligned_post, axis=0), axis=0)

    return {
        "recording_id": rid,
        "pre": rec_pre,
        "post": rec_post,
        "sfreq": sfreq,
        "cycle_len": cycle_len,
        "channels": ",".join(wanted),
        "n_bins_pre": n_bins_by_phase[PRE_PHASE],
        "n_bins_post": n_bins_by_phase[POST_PHASE],
    }


def _sem(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] <= 1:
        return np.zeros(arr.shape[1], dtype=float)
    return arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])


def _two_f_amplitude(wave: np.ndarray) -> float:
    coeff = np.fft.rfft(wave)[2]
    return float(2.0 * np.abs(coeff) / max(wave.size, 1))


def main() -> None:
    args = parse_args()
    mne.set_log_level("ERROR")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sources = discover_recording_sources(args.data_root, args.cache_root)
    tasks = [
        (
            source,
            args.stim_freq,
            args.bin_seconds,
            args.variance_z_threshold,
            args.min_bins_per_phase,
            not args.no_cache,
            args.channel_std_min_ratio,
            args.channel_std_max_ratio,
            not args.no_channel_qc,
            not args.no_phase_align,
        )
        for source in sources
    ]

    results: List[dict] = []
    if args.n_jobs <= 1:
        for task in tasks:
            results.append(per_recording_waveforms(task))
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(per_recording_waveforms, task) for task in tasks]
            for fut in as_completed(futures):
                results.append(fut.result())

    valid = [result for result in results if result and "pre" in result and "post" in result]
    skipped = [result for result in results if result and "error" in result]
    if not valid:
        for row in skipped:
            print(f"Skipped {row.get('recording_id')}: {row.get('error')}")
        raise SystemExit("No valid recording waveforms generated")

    cycle_len = int(valid[0]["cycle_len"])
    sfreq = float(valid[0]["sfreq"])
    pre_stack = np.stack([row["pre"] for row in valid], axis=0) * 1e6
    post_stack = np.stack([row["post"] for row in valid], axis=0) * 1e6

    time_ms = np.arange(cycle_len) / sfreq * 1000.0
    pre_mean = pre_stack.mean(axis=0)
    post_mean = post_stack.mean(axis=0)
    pre_sem = _sem(pre_stack)
    post_sem = _sem(post_stack)

    pre_amp_2f = _two_f_amplitude(pre_mean)
    post_amp_2f = _two_f_amplitude(post_mean)
    pre_norm = pre_mean / max(pre_amp_2f, np.finfo(float).tiny)
    post_norm = post_mean / max(post_amp_2f, np.finfo(float).tiny)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colors = {"pre": "#1f77b4", "post": "#d62728"}

    ax = axes[0]
    ax.plot(time_ms, pre_mean, label="Pre-adapt probe", color=colors["pre"], linewidth=2.0)
    ax.fill_between(time_ms, pre_mean - pre_sem, pre_mean + pre_sem, color=colors["pre"], alpha=0.18, linewidth=0)
    ax.plot(time_ms, post_mean, label="Post-adapt probe", color=colors["post"], linewidth=2.0)
    ax.fill_between(time_ms, post_mean - post_sem, post_mean + post_sem, color=colors["post"], alpha=0.18, linewidth=0)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.45)
    ax.set_title("Grand-average cycle")
    ax.set_xlabel(f"Time within {args.stim_freq:g} Hz stimulus cycle (ms)")
    ax.set_ylabel("Occipital CAR signal (uV)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(time_ms, pre_norm, label="Pre / 2F amp", color=colors["pre"], linewidth=2.0)
    ax.plot(time_ms, post_norm, label="Post / 2F amp", color=colors["post"], linewidth=2.0)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.45)
    ax.set_title("Shape after 2F normalization")
    ax.set_xlabel(f"Time within {args.stim_freq:g} Hz stimulus cycle (ms)")
    ax.set_ylabel("Normalized signal")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"Pre/post one-cycle SSVEP waveform, O1/O2/Oz CAR, n={len(valid)} recordings",
        fontsize=12,
    )

    png_path = args.output_dir / f"{args.output_stem}.png"
    fig.savefig(png_path, dpi=180)

    csv_path = args.output_dir / f"{args.output_stem}.csv"
    pd.DataFrame(
        {
            "time_ms": time_ms,
            "pre_mean_uV": pre_mean,
            "pre_sem_uV": pre_sem,
            "post_mean_uV": post_mean,
            "post_sem_uV": post_sem,
            "pre_2f_normalized": pre_norm,
            "post_2f_normalized": post_norm,
        }
    ).to_csv(csv_path, index=False)

    qc_path = args.output_dir / f"{args.output_stem}_recording_qc.csv"
    qc_rows = []
    for row in results:
        if not row:
            continue
        qc_rows.append(
            {
                "recording_id": row.get("recording_id"),
                "included": "pre" in row and "post" in row,
                "error": row.get("error", ""),
                "channels": row.get("channels", ""),
                "n_bins_pre": row.get("n_bins_pre", 0),
                "n_bins_post": row.get("n_bins_post", 0),
            }
        )
    pd.DataFrame(qc_rows).sort_values("recording_id").to_csv(qc_path, index=False)

    print(f"Saved plot: {png_path}")
    print(f"Saved waveform CSV: {csv_path}")
    print(f"Saved QC CSV: {qc_path}")
    print(f"Used recordings: {len(valid)} / {len(tasks)}")
    print(f"Grand mean 2F amplitude: pre={pre_amp_2f:.4g} uV, post={post_amp_2f:.4g} uV")
    if skipped:
        for row in skipped:
            print(f"Skipped {row.get('recording_id')}: {row.get('error')}")


if __name__ == "__main__":
    main()
