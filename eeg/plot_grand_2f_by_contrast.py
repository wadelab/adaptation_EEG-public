#!/usr/bin/env python3
"""Plot 2F-only grand-average bar chart by contrast condition.

Uses coherent recording-level outputs from:
- eeg/coherent_prepost_contrast.py

Grand average here is computed across recordings in magnitude domain,
combining pre- and post-adaptation probe estimates for each contrast.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2F grand-average bars by contrast")
    p.add_argument(
        "--input-csv",
        type=Path,
        default=Path("eeg/outputs_exp4_occipital_car/coherent_pre_post_recording_level.csv"),
        help="Recording-level coherent output CSV",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eeg/outputs_exp4_occipital_car"),
        help="Directory for plot and summary outputs",
    )
    p.add_argument(
        "--output-stem",
        type=str,
        default="grand_average_2F_by_contrast",
        help="Output filename stem written under --output-dir",
    )
    p.add_argument(
        "--title",
        type=str,
        default="Exp4 grand-average 2F amplitude by contrast (O1/O2/Oz, CAR)",
        help="Plot title",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rec = pd.read_csv(args.input_csv)
    if rec.empty:
        raise SystemExit(f"Input CSV is empty: {args.input_csv}")

    # Combine pre/post within each recording to keep this a single grand-average
    # bar per contrast condition.
    rec2 = (
        rec.groupby(["recording_id", "condition_contrast"], as_index=False)
        .agg(amplitude_2F=("amplitude_2F", "mean"))
    )

    summary = (
        rec2.groupby("condition_contrast", as_index=False)
        .agg(mean_amp_2F=("amplitude_2F", "mean"), sd_amp_2F=("amplitude_2F", "std"), n=("amplitude_2F", "count"))
        .sort_values("condition_contrast")
    )
    summary["sem_amp_2F"] = summary["sd_amp_2F"] / np.sqrt(summary["n"].clip(lower=1))

    x = np.arange(len(summary))
    y = summary["mean_amp_2F"].to_numpy()
    sem = summary["sem_amp_2F"].fillna(0).to_numpy()
    labels = [f"{c:g}" for c in summary["condition_contrast"].to_numpy()]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(x, y, yerr=sem, capsize=4, color="#d62728", alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Probe contrast")
    ax.set_ylabel("2F amplitude (a.u.)")
    ax.set_title(args.title)
    ax.grid(axis="y", alpha=0.25)

    for i, b in enumerate(bars):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{y[i]:.2e}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90,
        )

    fig.tight_layout()

    out_png = args.output_dir / f"{args.output_stem}.png"
    out_csv = args.output_dir / f"{args.output_stem}.csv"
    fig.savefig(out_png, dpi=180)
    summary.to_csv(out_csv, index=False)

    print(f"Saved plot: {out_png}")
    print(f"Saved summary: {out_csv}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
