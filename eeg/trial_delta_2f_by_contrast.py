#!/usr/bin/env python3
"""Trialwise pre/post 2F amplitude and SNR change analysis for exp4 SSVEP.

For each recording and trial:
- compute coherent 2F amplitude separately in pre_probe and post_probe
- compute a local sideband noise floor around 2F
- compute 2F SNR = 2F amplitude / mean sideband amplitude
- average across selected occipital sensors within each phase
- take post - pre as the trialwise delta

Group statistics are run on subject-level mean deltas by contrast to avoid
pseudoreplication across trials.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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
PHASES = ("pre_probe", "post_probe")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Trialwise pre/post 2F amplitude and SNR delta by contrast")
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
        "--output-prefix",
        type=str,
        default="trial_delta_2F",
        help="Prefix for CSV/PNG outputs written to --output-dir",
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
        "--snr-sideband-width-hz",
        type=float,
        default=4.0,
        help="Half-width of the sideband window around 2F used for local noise-floor estimation",
    )
    p.add_argument(
        "--min-kept-bins-per-phase",
        type=int,
        default=3,
        help="Minimum number of retained 1 s bins required in both pre and post phases for a paired trial to enter subject/group summaries",
    )
    p.add_argument(
        "--variance-z-threshold",
        type=float,
        default=3.5,
        help="Reject 1 s bins with outlying log-variance using a robust z-score threshold",
    )
    p.add_argument(
        "--eeg-channels",
        type=str,
        default="O1,O2,Oz",
        help="Comma-separated EEG channels to average within trial",
    )
    p.add_argument(
        "--channel-std-min-ratio",
        type=float,
        default=0.1,
        help="Drop selected channels whose raw std is below this fraction of the median positive raw std before CAR",
    )
    p.add_argument(
        "--channel-std-max-ratio",
        type=float,
        default=5.0,
        help="Drop selected channels whose raw std is above this multiple of the median positive raw std before CAR",
    )
    p.add_argument("--no-channel-qc", action="store_true", help="Disable pre-CAR channel-level QC")
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--no-cache", action="store_true", help="Ignore cached FIF files and re-read ANT CNT data")
    return p.parse_args()


def _resolve_occipital_channels(raw, eeg_channels: str) -> List[str]:
    requested = [part.strip() for part in eeg_channels.split(",") if part.strip()]
    name_map = {ch.lower(): ch for ch in raw.ch_names}
    return [name_map[ch.lower()] for ch in requested if ch.lower() in name_map]


def _compute_trial_phase_metrics(
    raw,
    interval,
    recording_id: str,
    stim_freq: float,
    bin_len: int,
    variance_z_threshold: float,
    snr_sideband_width_hz: float,
) -> Optional[dict]:
    length = interval.end_sample - interval.start_sample
    n_bins_candidate = length // bin_len
    usable = list(usable_bin_indices(n_bins_candidate))
    if not usable:
        return None

    segments = []
    for bin_index in usable:
        start = interval.start_sample + bin_index * bin_len
        stop = start + bin_len
        seg = raw.get_data(start=start, stop=stop)
        if seg.shape[-1] != bin_len:
            continue
        segments.append(seg)

    if not segments:
        return None

    data = np.stack(segments, axis=0)
    keep_mask, _ = variance_reject_mask(data, z_threshold=variance_z_threshold)
    kept = data[keep_mask]
    n_bins_kept = int(kept.shape[0])
    if n_bins_kept == 0:
        return None

    demeaned = kept - kept.mean(axis=-1, keepdims=True)
    freqs = np.fft.rfftfreq(bin_len, d=1.0 / float(raw.info["sfreq"]))
    target_2f = 2.0 * stim_freq
    idx_2f = int(np.argmin(np.abs(freqs - target_2f)))
    sideband_mask = (np.abs(freqs - target_2f) <= float(snr_sideband_width_hz)) & (np.arange(freqs.size) != idx_2f)
    sideband_indices = np.flatnonzero(sideband_mask)
    if sideband_indices.size == 0:
        return None
    fft_vals = np.fft.rfft(demeaned, axis=-1)
    coh = (2.0 / max(bin_len, 1)) * fft_vals.mean(axis=0)
    amp_spectrum = np.abs(coh)
    amp_by_channel = amp_spectrum[:, idx_2f]
    noise_by_channel = amp_spectrum[:, sideband_indices].mean(axis=1)
    amplitude_2f = float(np.mean(amp_by_channel))
    noise_sideband_2f = float(np.mean(noise_by_channel))
    snr_2f = amplitude_2f / max(noise_sideband_2f, np.finfo(float).tiny)

    return {
        "recording_id": recording_id,
        "trial_index": int(interval.trial_index),
        "phase": str(interval.phase),
        "condition_code": int(interval.condition_code) if interval.condition_code is not None else np.nan,
        "condition_contrast": float(interval.condition_contrast) if interval.condition_contrast is not None else np.nan,
        "amplitude_2F": amplitude_2f,
        "noise_sideband_2F": noise_sideband_2f,
        "snr_2F": float(snr_2f),
        "n_channels": int(len(raw.ch_names)),
        "n_bins_candidate": int(n_bins_candidate),
        "n_bins_dropped_onset": int(max(n_bins_candidate - len(usable), 0)),
        "n_bins_kept": n_bins_kept,
        "n_bins_dropped_variance": int(max(len(segments) - n_bins_kept, 0)),
    }


def per_recording_rows(
    task: Tuple[RecordingSource, float, float, float, str, bool, float, float, bool, float, int]
) -> Tuple[List[dict], List[dict], dict]:
    source, stim_freq, bin_seconds, variance_z_threshold, eeg_channels, use_cache, channel_std_min_ratio, channel_std_max_ratio, use_channel_qc, snr_sideband_width_hz, min_kept_bins_per_phase = task
    recording_id = source.recording_id
    recording_meta = {
        "recording_id": recording_id,
        "status": "ok",
        "requested_channels": "",
        "selected_channels": "",
        "channel_qc_dropped": "",
        "channel_qc_fallback_used": False,
        "channel_qc_median_positive_std": np.nan,
        "n_phase_intervals_total": 0,
        "n_phase_intervals_pre_probe": 0,
        "n_phase_intervals_post_probe": 0,
    }

    if use_cache and source.raw_fif and source.intervals_csv:
        raw = load_cached_raw(source.raw_fif)
        intervals = load_cached_intervals(source.intervals_csv)
    else:
        if source.cnt_path is None or source.trg_path is None:
            recording_meta["status"] = "missing_input"
            return [], [], recording_meta
        raw, _ = load_raw_auto(source.cnt_path)
        sfreq = float(raw.info["sfreq"])
        trigger_events = load_triggers(source.trg_path)
        intervals = build_intervals(trigger_events, sfreq, raw.n_times, COND_MAP)

    wanted = _resolve_occipital_channels(raw, eeg_channels)
    recording_meta["requested_channels"] = ",".join(wanted)
    if len(wanted) < 2:
        recording_meta["status"] = "insufficient_requested_channels"
        return [], [], recording_meta
    if use_channel_qc:
        qc = select_channels_by_raw_std(
            raw,
            wanted,
            min_ratio=channel_std_min_ratio,
            max_ratio=channel_std_max_ratio,
            min_channels=2,
        )
        wanted = qc.kept_channels
        recording_meta["channel_qc_dropped"] = ",".join(qc.dropped_channels)
        recording_meta["channel_qc_fallback_used"] = bool(qc.fallback_used)
        recording_meta["channel_qc_median_positive_std"] = qc.median_positive_std
    if len(wanted) < 2:
        recording_meta["status"] = "insufficient_channels_after_qc"
        return [], [], recording_meta
    recording_meta["selected_channels"] = ",".join(wanted)
    raw.pick(wanted)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    intervals = [
        iv
        for iv in intervals
        if iv.phase in PHASES and iv.condition_code in COND_MAP and iv.condition_contrast is not None
    ]
    recording_meta["n_phase_intervals_total"] = len(intervals)
    recording_meta["n_phase_intervals_pre_probe"] = sum(iv.phase == "pre_probe" for iv in intervals)
    recording_meta["n_phase_intervals_post_probe"] = sum(iv.phase == "post_probe" for iv in intervals)
    if not intervals:
        recording_meta["status"] = "no_probe_intervals"
        return [], [], recording_meta

    bin_len = int(round(bin_seconds * float(raw.info["sfreq"])))
    if bin_len <= 1:
        recording_meta["status"] = "invalid_bin_length"
        return [], [], recording_meta

    phase_rows = []
    for interval in intervals:
        row = _compute_trial_phase_metrics(
            raw,
            interval,
            recording_id=recording_id,
            stim_freq=stim_freq,
            bin_len=bin_len,
            variance_z_threshold=variance_z_threshold,
            snr_sideband_width_hz=snr_sideband_width_hz,
        )
        if row is not None:
            row["passes_min_bins_phase"] = bool(row["n_bins_kept"] >= int(min_kept_bins_per_phase))
            phase_rows.append(row)

    if not phase_rows:
        recording_meta["status"] = "no_phase_rows"
        return [], [], recording_meta

    phase_df = pd.DataFrame(phase_rows)
    pivot = phase_df.pivot_table(
        index=["recording_id", "trial_index", "condition_code", "condition_contrast"],
        columns="phase",
        values=[
            "amplitude_2F",
            "noise_sideband_2F",
            "snr_2F",
            "n_bins_candidate",
            "n_bins_dropped_onset",
            "n_bins_kept",
            "n_bins_dropped_variance",
        ],
        aggfunc="first",
    )
    if pivot.empty:
        return phase_rows, []

    pivot.columns = [f"{value}_{phase}" for value, phase in pivot.columns]
    trial_df = pivot.reset_index()
    required_cols = [
        "amplitude_2F_pre_probe",
        "amplitude_2F_post_probe",
        "noise_sideband_2F_pre_probe",
        "noise_sideband_2F_post_probe",
        "snr_2F_pre_probe",
        "snr_2F_post_probe",
    ]
    trial_df = trial_df.dropna(subset=required_cols)
    if trial_df.empty:
        recording_meta["status"] = "no_paired_trials"
        return phase_rows, [], recording_meta

    trial_df["min_bins_kept_across_phases"] = trial_df[
        ["n_bins_kept_pre_probe", "n_bins_kept_post_probe"]
    ].min(axis=1)
    trial_df["passes_min_bins"] = (
        (trial_df["n_bins_kept_pre_probe"] >= int(min_kept_bins_per_phase))
        & (trial_df["n_bins_kept_post_probe"] >= int(min_kept_bins_per_phase))
    )

    trial_df["delta_2F_post_minus_pre"] = (
        trial_df["amplitude_2F_post_probe"] - trial_df["amplitude_2F_pre_probe"]
    )
    trial_df["delta_noise_sideband_2F_post_minus_pre"] = (
        trial_df["noise_sideband_2F_post_probe"] - trial_df["noise_sideband_2F_pre_probe"]
    )
    trial_df["delta_snr_2F_post_minus_pre"] = (
        trial_df["snr_2F_post_probe"] - trial_df["snr_2F_pre_probe"]
    )
    trial_df["recording_id"] = trial_df["recording_id"].astype(str)
    trial_df["trial_index"] = trial_df["trial_index"].astype(int)
    return phase_rows, trial_df.to_dict("records"), recording_meta


def _ttest_vs_zero(values: pd.Series) -> Tuple[float, float]:
    clean = values.dropna().to_numpy(dtype=float)
    if clean.size < 2:
        return np.nan, np.nan
    result = stats.ttest_1samp(clean, popmean=0.0, nan_policy="omit")
    return float(result.statistic), float(result.pvalue)


def _effect_size_dz(values: pd.Series) -> float:
    clean = values.dropna().to_numpy(dtype=float)
    if clean.size < 2:
        return np.nan
    sd = float(np.std(clean, ddof=1))
    if sd <= 0:
        return np.nan
    return float(np.mean(clean) / sd)


def _robust_z_scores(values: pd.Series, log_scale: bool = False) -> pd.Series:
    clean = pd.to_numeric(values, errors="coerce").astype(float)
    if log_scale:
        clean = clean.where(clean > 0)
        clean = clean.map(lambda x: np.log10(x) if pd.notna(x) else np.nan)
    median = clean.median(skipna=True)
    mad = (clean - median).abs().median(skipna=True)
    if not np.isfinite(mad) or mad < 1e-12:
        return pd.Series(np.zeros(len(clean), dtype=float), index=clean.index)
    robust_z = 0.6744897501960817 * (clean - median) / mad
    return robust_z


def _flag_robust_high(values: pd.Series, z_threshold: float = 3.5, log_scale: bool = False) -> pd.Series:
    return _robust_z_scores(values, log_scale=log_scale) > float(z_threshold)


def _flag_robust_low(values: pd.Series, z_threshold: float = 3.5, log_scale: bool = False) -> pd.Series:
    return _robust_z_scores(values, log_scale=log_scale) < -float(z_threshold)


def _add_metric_stats(
    group_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    delta_col: str,
    metric_tag: str,
) -> pd.DataFrame:
    rows = []
    for contrast, sdf in subject_df.groupby("condition_contrast"):
        rows.append(
            {
                "condition_contrast": float(contrast),
                f"t_stat_{metric_tag}_vs_zero": _ttest_vs_zero(sdf[delta_col])[0],
                f"p_value_{metric_tag}_vs_zero": _ttest_vs_zero(sdf[delta_col])[1],
                f"effect_size_{metric_tag}_dz": _effect_size_dz(sdf[delta_col]),
            }
        )
    return group_df.merge(pd.DataFrame(rows), on="condition_contrast", how="left")


def _plot_metric_panel(
    ax,
    subject_df: pd.DataFrame,
    group_df: pd.DataFrame,
    contrasts: list[float],
    delta_col: str,
    sem_col: str,
    y_label: str,
    panel_title: str,
    color: str,
) -> None:
    group_lookup = group_df.set_index("condition_contrast")
    for _, sdf in subject_df.groupby("recording_id"):
        sdf = sdf.set_index("condition_contrast").reindex(contrasts)
        ax.plot(
            contrasts,
            sdf[delta_col].to_numpy(),
            color="#bdbdbd",
            alpha=0.7,
            linewidth=1.0,
            marker="o",
            markersize=3,
        )

    ax.errorbar(
        contrasts,
        group_lookup.loc[contrasts, delta_col].to_numpy(),
        yerr=group_lookup.loc[contrasts, sem_col].fillna(0).to_numpy(),
        color=color,
        linewidth=2.2,
        marker="o",
        markersize=6,
        capsize=4,
        zorder=5,
    )
    ax.axhline(0.0, color="#7f7f7f", linewidth=1.0, linestyle="--", alpha=0.8)
    ax.set_title(panel_title)
    ax.set_xlabel("Probe contrast")
    ax.set_ylabel(y_label)
    ax.set_xticks(contrasts)
    ax.set_xticklabels([f"{contrast:g}" for contrast in contrasts])
    ax.grid(axis="y", alpha=0.25)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sources = discover_recording_sources(args.data_root, args.cache_root)
    tasks = [
        (
            source,
            args.stim_freq,
            args.bin_seconds,
            args.variance_z_threshold,
            args.eeg_channels,
            not args.no_cache,
            args.channel_std_min_ratio,
            args.channel_std_max_ratio,
            not args.no_channel_qc,
            args.snr_sideband_width_hz,
            args.min_kept_bins_per_phase,
        )
        for source in sources
    ]

    phase_rows: List[dict] = []
    trial_rows: List[dict] = []
    recording_meta_rows: List[dict] = []
    if args.n_jobs <= 1:
        for task in tasks:
            phase_part, trial_part, meta_part = per_recording_rows(task)
            phase_rows.extend(phase_part)
            trial_rows.extend(trial_part)
            recording_meta_rows.append(meta_part)
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futures = [ex.submit(per_recording_rows, task) for task in tasks]
            for fut in as_completed(futures):
                phase_part, trial_part, meta_part = fut.result()
                phase_rows.extend(phase_part)
                trial_rows.extend(trial_part)
                recording_meta_rows.append(meta_part)

    if not trial_rows:
        raise SystemExit("No paired pre/post trial deltas generated")

    phase_df = pd.DataFrame(phase_rows).sort_values(["recording_id", "trial_index", "phase"])
    trial_df = pd.DataFrame(trial_rows).sort_values(["recording_id", "condition_contrast", "trial_index"])
    analysis_trial_df = trial_df[trial_df["passes_min_bins"]].copy()
    if analysis_trial_df.empty:
        raise SystemExit("No paired trials passed the minimum-kept-bins criterion")

    phase_path = args.output_dir / f"{args.output_prefix}_phase_level.csv"
    trial_path = args.output_dir / f"{args.output_prefix}_trial_level.csv"
    phase_df.to_csv(phase_path, index=False)
    trial_df.to_csv(trial_path, index=False)

    paired_counts_df = (
        trial_df.groupby(["recording_id", "condition_contrast"], as_index=False)
        .agg(
            n_trials_total_paired=("trial_index", "count"),
            n_trials_passing_min_bins=("passes_min_bins", "sum"),
        )
    )
    subject_df = (
        analysis_trial_df.groupby(["recording_id", "condition_contrast"], as_index=False)
        .agg(
            mean_pre_2F=("amplitude_2F_pre_probe", "mean"),
            mean_post_2F=("amplitude_2F_post_probe", "mean"),
            mean_delta_2F=("delta_2F_post_minus_pre", "mean"),
            sd_delta_2F=("delta_2F_post_minus_pre", "std"),
            mean_pre_noise_sideband_2F=("noise_sideband_2F_pre_probe", "mean"),
            mean_post_noise_sideband_2F=("noise_sideband_2F_post_probe", "mean"),
            mean_delta_noise_sideband_2F=("delta_noise_sideband_2F_post_minus_pre", "mean"),
            sd_delta_noise_sideband_2F=("delta_noise_sideband_2F_post_minus_pre", "std"),
            mean_pre_snr_2F=("snr_2F_pre_probe", "mean"),
            mean_post_snr_2F=("snr_2F_post_probe", "mean"),
            mean_delta_snr_2F=("delta_snr_2F_post_minus_pre", "mean"),
            sd_delta_snr_2F=("delta_snr_2F_post_minus_pre", "std"),
            n_trials=("delta_2F_post_minus_pre", "count"),
        )
        .sort_values(["condition_contrast", "recording_id"])
    )
    subject_df = subject_df.merge(paired_counts_df, on=["recording_id", "condition_contrast"], how="left")
    subject_path = args.output_dir / f"{args.output_prefix}_subject_level.csv"
    subject_df.to_csv(subject_path, index=False)

    group_df = (
        subject_df.groupby("condition_contrast", as_index=False)
        .agg(
            mean_delta_2F=("mean_delta_2F", "mean"),
            sd_delta_2F=("mean_delta_2F", "std"),
            mean_delta_noise_sideband_2F=("mean_delta_noise_sideband_2F", "mean"),
            sd_delta_noise_sideband_2F=("mean_delta_noise_sideband_2F", "std"),
            mean_delta_snr_2F=("mean_delta_snr_2F", "mean"),
            sd_delta_snr_2F=("mean_delta_snr_2F", "std"),
            n_subjects=("mean_delta_2F", "count"),
            mean_trials_per_subject=("n_trials", "mean"),
        )
        .sort_values("condition_contrast")
    )
    group_df["sem_delta_2F"] = group_df["sd_delta_2F"] / np.sqrt(group_df["n_subjects"].clip(lower=1))
    group_df["sem_delta_noise_sideband_2F"] = group_df["sd_delta_noise_sideband_2F"] / np.sqrt(
        group_df["n_subjects"].clip(lower=1)
    )
    group_df["sem_delta_snr_2F"] = group_df["sd_delta_snr_2F"] / np.sqrt(group_df["n_subjects"].clip(lower=1))
    group_df = _add_metric_stats(group_df, subject_df, "mean_delta_2F", "2F")
    group_df = _add_metric_stats(group_df, subject_df, "mean_delta_noise_sideband_2F", "noise_sideband_2F")
    group_df = _add_metric_stats(group_df, subject_df, "mean_delta_snr_2F", "snr_2F")
    group_path = args.output_dir / f"{args.output_prefix}_group_summary.csv"
    group_df.to_csv(group_path, index=False)

    recording_summary_df = pd.DataFrame(recording_meta_rows).sort_values("recording_id")
    phase_summary_df = (
        phase_df.groupby("recording_id", as_index=False)
        .agg(
            n_phase_rows_total=("phase", "count"),
            n_phase_rows_passing_min_bins=("passes_min_bins_phase", "sum"),
            total_bins_candidate=("n_bins_candidate", "sum"),
            total_bins_dropped_onset=("n_bins_dropped_onset", "sum"),
            total_bins_kept=("n_bins_kept", "sum"),
            total_bins_dropped_variance=("n_bins_dropped_variance", "sum"),
            mean_noise_sideband_2F_all=("noise_sideband_2F", "mean"),
        )
    )
    phase_by_phase_df = (
        phase_df.groupby(["recording_id", "phase"], as_index=False)
        .agg(
            mean_bins_kept=("n_bins_kept", "mean"),
            min_bins_kept=("n_bins_kept", "min"),
            mean_noise_sideband_2F=("noise_sideband_2F", "mean"),
        )
        .pivot(index="recording_id", columns="phase")
    )
    if not phase_by_phase_df.empty:
        phase_by_phase_df.columns = [f"{value}_{phase}" for value, phase in phase_by_phase_df.columns]
        phase_by_phase_df = phase_by_phase_df.reset_index()
        recording_summary_df = recording_summary_df.merge(phase_by_phase_df, on="recording_id", how="left")

    trial_summary_df = (
        trial_df.groupby("recording_id", as_index=False)
        .agg(
            n_trial_pairs_total=("trial_index", "count"),
            n_trial_pairs_passing_min_bins=("passes_min_bins", "sum"),
            mean_min_bins_kept_across_phases=("min_bins_kept_across_phases", "mean"),
            min_min_bins_kept_across_phases=("min_bins_kept_across_phases", "min"),
        )
    )
    recording_summary_df = recording_summary_df.merge(phase_summary_df, on="recording_id", how="left")
    recording_summary_df = recording_summary_df.merge(trial_summary_df, on="recording_id", how="left")

    recording_delta_df = (
        subject_df.groupby("recording_id", as_index=False)
        .agg(
            max_abs_mean_delta_2F=("mean_delta_2F", lambda s: float(s.abs().max())),
            mean_abs_mean_delta_2F=("mean_delta_2F", lambda s: float(s.abs().mean())),
            max_abs_mean_delta_snr_2F=("mean_delta_snr_2F", lambda s: float(s.abs().max())),
            mean_abs_mean_delta_snr_2F=("mean_delta_snr_2F", lambda s: float(s.abs().mean())),
        )
    )
    recording_summary_df = recording_summary_df.merge(recording_delta_df, on="recording_id", how="left")
    recording_summary_df["min_kept_bins_per_phase_required"] = int(args.min_kept_bins_per_phase)
    recording_summary_df["total_bins_after_onset"] = (
        recording_summary_df["total_bins_candidate"] - recording_summary_df["total_bins_dropped_onset"]
    )
    recording_summary_df["variance_bin_loss_fraction"] = (
        recording_summary_df["total_bins_dropped_variance"] / recording_summary_df["total_bins_after_onset"]
    )
    recording_summary_df["phase_retention_fraction"] = (
        recording_summary_df["n_phase_rows_passing_min_bins"] / recording_summary_df["n_phase_rows_total"]
    )
    recording_summary_df["paired_trial_retention_fraction"] = (
        recording_summary_df["n_trial_pairs_passing_min_bins"] / recording_summary_df["n_trial_pairs_total"]
    )
    recording_summary_df["flag_channel_drop"] = (
        recording_summary_df["channel_qc_dropped"].fillna("").str.len() > 0
    )
    recording_summary_df["flag_low_trial_retention"] = _flag_robust_low(
        recording_summary_df["paired_trial_retention_fraction"]
    )
    recording_summary_df["flag_high_noise_sideband_2F"] = _flag_robust_high(
        recording_summary_df["mean_noise_sideband_2F_all"], log_scale=True
    )
    recording_summary_df["flag_high_variance_bin_loss"] = _flag_robust_high(
        recording_summary_df["variance_bin_loss_fraction"], log_scale=True
    )
    recording_summary_df["flag_extreme_subject_delta_2F"] = _flag_robust_high(
        recording_summary_df["max_abs_mean_delta_2F"], log_scale=True
    )
    recording_summary_df["flag_any_qc"] = (
        recording_summary_df[
            [
                "flag_channel_drop",
                "flag_low_trial_retention",
                "flag_high_noise_sideband_2F",
                "flag_high_variance_bin_loss",
                "flag_extreme_subject_delta_2F",
            ]
        ]
        .fillna(False)
        .any(axis=1)
    )
    recording_qc_path = args.output_dir / f"{args.output_prefix}_recording_qc_summary.csv"
    recording_summary_df.to_csv(recording_qc_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)
    contrasts = sorted(group_df["condition_contrast"].unique())
    _plot_metric_panel(
        axes[0],
        subject_df,
        group_df,
        contrasts,
        delta_col="mean_delta_2F",
        sem_col="sem_delta_2F",
        y_label="Post - pre 2F amplitude (a.u.)",
        panel_title="Amplitude change",
        color="#1f1f1f",
    )
    _plot_metric_panel(
        axes[1],
        subject_df,
        group_df,
        contrasts,
        delta_col="mean_delta_snr_2F",
        sem_col="sem_delta_snr_2F",
        y_label="Post - pre 2F SNR",
        panel_title="SNR change",
        color="#2c7f5e",
    )
    plot_title = args.title.strip() or "Trialwise 2F amplitude and SNR change by contrast"
    fig.suptitle(
        f"{plot_title}\nSNR = 10 Hz amplitude / mean sidebands within +/-{args.snr_sideband_width_hz:g} Hz",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])

    fig_path = args.output_dir / f"{args.output_prefix}_by_contrast.png"
    fig.savefig(fig_path, dpi=180)

    print(f"Saved: {phase_path}")
    print(f"Saved: {trial_path}")
    print(f"Saved: {subject_path}")
    print(f"Saved: {group_path}")
    print(f"Saved: {recording_qc_path}")
    print(f"Saved: {fig_path}")
    print(f"n_subjects_used: {subject_df['recording_id'].nunique()}")
    print(f"n_paired_trials_total: {len(trial_df)}")
    print(f"n_paired_trials_used: {len(analysis_trial_df)}")


if __name__ == "__main__":
    main()
