#!/usr/bin/env python3
"""One-time ANT -> MNE conversion cache for exp4 luminance SSVEP EEG.

The expensive ANT import happens once per recording. Outputs are written to a
new data directory as downsampled, annotated MNE-compatible files plus trigger
sidecars that preserve the original event information.

Per-recording outputs:
- <recording>_annotated_200hz_raw.fif
- <recording>_events_200hz-eve.fif
- <recording>_events_200hz.csv
- <recording>_intervals_200hz.csv
- <recording>_conversion_meta.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import mne
import numpy as np
import pandas as pd

from exp4_cache_io import DEFAULT_CACHE_ROOT, DEFAULT_RAW_DATA_ROOT
from exp4_ssvep_pipeline import build_intervals, discover_recordings, intervals_to_annotations, load_triggers


DEFAULT_DATA_ROOT = DEFAULT_RAW_DATA_ROOT
DEFAULT_OUTPUT_ROOT = DEFAULT_CACHE_ROOT
COND_MAP = {1: 0.05, 2: 0.10, 3: 0.20, 4: 0.40, 5: 0.60, 6: 0.80}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache exp4 ANT CNT recordings as downsampled MNE FIF files")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Directory containing raw .cnt/.trg recordings",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="New data directory for cached MNE-compatible outputs",
    )
    parser.add_argument(
        "--target-sfreq",
        type=float,
        default=200.0,
        help="Resample target frequency in Hz (default: 200)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="If > 0, convert only the first N recordings",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cached files",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of recordings to convert in parallel",
    )
    return parser.parse_args()


def load_raw_auto(cnt_path: Path) -> tuple[mne.io.BaseRaw, str]:
    try:
        return mne.io.read_raw_cnt(cnt_path, preload=True, verbose=False), "read_raw_cnt"
    except Exception:
        return mne.io.read_raw_ant(cnt_path, preload=True, verbose=False), "read_raw_ant"


def event_label(code: int) -> str:
    phase_start = {106: "pre_probe_start", 102: "adapt_start", 100: "post_probe_start"}
    phase_end = {107: "pre_probe_end", 103: "adapt_end", 101: "post_probe_end"}
    if code in COND_MAP:
        return f"contrast_{COND_MAP[code]:g}"
    if code in phase_start:
        return phase_start[code]
    if code in phase_end:
        return phase_end[code]
    return f"code_{code}"


def cache_dir_for_recording(data_root: Path, output_root: Path, cnt_path: Path) -> Path:
    rel_parent = cnt_path.parent.relative_to(data_root)
    if str(rel_parent) == ".":
        return output_root / cnt_path.stem
    return output_root / rel_parent / cnt_path.stem


def resampled_sample(time_s: float, sfreq: float, n_times: int) -> int:
    if n_times <= 1:
        return 0
    return int(np.clip(np.round(time_s * sfreq), 0, n_times - 1))


def build_event_rows(trigger_events, sfreq_out: float, n_times_out: int) -> tuple[np.ndarray, pd.DataFrame]:
    rows = []
    events = []
    for ev in trigger_events:
        sample_out = resampled_sample(ev.time_s, sfreq_out, n_times_out)
        rows.append(
            {
                "time_s": float(ev.time_s),
                "sample_raw_original": int(ev.sample_raw),
                "sample_cached": sample_out,
                "code": int(ev.code),
                "label": event_label(int(ev.code)),
            }
        )
        events.append([sample_out, 0, int(ev.code)])
    if events:
        events_arr = np.asarray(events, dtype=int)
    else:
        events_arr = np.zeros((0, 3), dtype=int)
    return events_arr, pd.DataFrame(rows)


def build_interval_rows(intervals, sfreq_out: float, n_times_out: int) -> pd.DataFrame:
    rows = []
    for iv in intervals:
        start_cached = resampled_sample(iv.start_time_s, sfreq_out, n_times_out)
        end_cached = int(np.clip(np.round(iv.end_time_s * sfreq_out), start_cached + 1, n_times_out))
        row = asdict(iv)
        row["start_sample_original"] = int(iv.start_sample)
        row["end_sample_original"] = int(iv.end_sample)
        row["start_sample_cached"] = start_cached
        row["end_sample_cached"] = end_cached
        row["duration_s_cached"] = float((end_cached - start_cached) / sfreq_out)
        rows.append(row)
    return pd.DataFrame(rows)


def expected_outputs(cache_dir: Path, recording_id: str, target_sfreq: float) -> dict[str, Path]:
    sfreq_tag = f"{int(round(target_sfreq))}hz"
    return {
        "raw_fif": cache_dir / f"{recording_id}_annotated_{sfreq_tag}_raw.fif",
        "events_fif": cache_dir / f"{recording_id}_events_{sfreq_tag}-eve.fif",
        "events_csv": cache_dir / f"{recording_id}_events_{sfreq_tag}.csv",
        "intervals_csv": cache_dir / f"{recording_id}_intervals_{sfreq_tag}.csv",
        "meta_json": cache_dir / f"{recording_id}_conversion_meta.json",
    }


def convert_recording(
    *,
    cnt_path: Path,
    trg_path: Path,
    data_root: Path,
    output_root: Path,
    target_sfreq: float,
    overwrite: bool,
) -> dict:
    recording_id = cnt_path.stem
    cache_dir = cache_dir_for_recording(data_root, output_root, cnt_path)
    paths = expected_outputs(cache_dir, recording_id, target_sfreq)

    if not overwrite and all(path.exists() for path in paths.values()):
        return {
            "recording_id": recording_id,
            "status": "skipped",
            "cache_dir": str(cache_dir),
            "raw_fif": str(paths["raw_fif"]),
        }

    cache_dir.mkdir(parents=True, exist_ok=True)

    raw, loader_name = load_raw_auto(cnt_path)
    sfreq_in = float(raw.info["sfreq"])
    n_times_in = int(raw.n_times)
    n_channels = len(raw.ch_names)

    trigger_events = load_triggers(trg_path)
    intervals = build_intervals(trigger_events, sfreq_in, n_times_in, COND_MAP)
    raw.set_annotations(intervals_to_annotations(intervals, sfreq_in))

    if not np.isclose(sfreq_in, target_sfreq):
        raw.resample(target_sfreq, npad="auto", verbose=False)

    sfreq_out = float(raw.info["sfreq"])
    n_times_out = int(raw.n_times)

    events_arr, events_df = build_event_rows(trigger_events, sfreq_out, n_times_out)
    intervals_df = build_interval_rows(intervals, sfreq_out, n_times_out)

    raw.save(paths["raw_fif"], overwrite=True, verbose=False)
    if len(events_arr):
        mne.write_events(paths["events_fif"], events_arr, overwrite=True, verbose=False)
    events_df.to_csv(paths["events_csv"], index=False)
    intervals_df.to_csv(paths["intervals_csv"], index=False)

    meta = {
        "recording_id": recording_id,
        "source_cnt": str(cnt_path),
        "source_trg": str(trg_path),
        "loader": loader_name,
        "sfreq_original_hz": sfreq_in,
        "sfreq_cached_hz": sfreq_out,
        "n_times_original": n_times_in,
        "n_times_cached": n_times_out,
        "n_channels": n_channels,
        "n_trigger_events": len(trigger_events),
        "n_intervals": len(intervals),
        "annotations_embedded_in_raw": True,
    }
    paths["meta_json"].write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "recording_id": recording_id,
        "status": "ok",
        "cache_dir": str(cache_dir),
        "raw_fif": str(paths["raw_fif"]),
        "loader": loader_name,
        "sfreq_original_hz": sfreq_in,
        "sfreq_cached_hz": sfreq_out,
        "n_trigger_events": len(trigger_events),
        "n_intervals": len(intervals),
    }


def task_wrapper(task: tuple[str, str, str, str, float, bool]) -> dict:
    cnt_s, trg_s, data_root_s, output_root_s, target_sfreq, overwrite = task
    return convert_recording(
        cnt_path=Path(cnt_s),
        trg_path=Path(trg_s),
        data_root=Path(data_root_s),
        output_root=Path(output_root_s),
        target_sfreq=target_sfreq,
        overwrite=overwrite,
    )


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    pairs = discover_recordings(args.data_root)
    if args.max_files > 0:
        pairs = pairs[: args.max_files]
    if not pairs:
        raise SystemExit(f"No .cnt/.trg pairs found in {args.data_root}")

    tasks = [
        (str(cnt_path), str(trg_path), str(args.data_root), str(args.output_root), args.target_sfreq, args.overwrite)
        for cnt_path, trg_path in pairs
    ]

    results: list[dict] = []
    if args.n_jobs <= 1:
        for task in tasks:
            results.append(task_wrapper(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
            futures = [executor.submit(task_wrapper, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())

    summary = pd.DataFrame(results).sort_values(["status", "recording_id"]).reset_index(drop=True)
    summary_path = args.output_root / "conversion_summary.csv"
    summary.to_csv(summary_path, index=False)

    ok = int((summary["status"] == "ok").sum()) if not summary.empty else 0
    skipped = int((summary["status"] == "skipped").sum()) if not summary.empty else 0
    print(f"Converted: {ok}")
    print(f"Skipped existing: {skipped}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
