#!/usr/bin/env python3
"""Regenerate EEG summary plots from pre-computed CSVs using the shared visual style.

Reads from eeg/outputs_exp4_occipital_car/ and writes styled PNGs to
eeg/figures/.

Three plots:
    1. Grand-average 2F amplitude by contrast (pre+post combined)
    2. Pre vs post 2F amplitude by contrast (grouped bars)
    3. Trial-level pre->post delta in 2F amplitude and SNR (group mean + SEM only)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path("eeg/outputs_exp4_occipital_car")
OUT_DIR  = Path("eeg/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Shared style ───────────────────────────────────────────────────────────────
PRE_COLOR  = "#888888"   # grey
POST_COLOR = "#c05050"   # dusty red
SNR_COLOR  = "#4a72b0"   # steel blue
BAR_ALPHA  = 0.65
BAR_LW     = 0.9

plt.rcParams.update({
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "font.size":         10,
})


# ── 1. Grand-average 2F by contrast ───────────────────────────────────────────
def plot_grand_average() -> None:
    rec = pd.read_csv(DATA_DIR / "coherent_pre_post_recording_level.csv")
    rec2 = (
        rec.groupby(["recording_id", "condition_contrast"], as_index=False)
        .agg(amplitude_2F=("amplitude_2F", "mean"))
    )
    summary = (
        rec2.groupby("condition_contrast", as_index=False)
        .agg(mean=("amplitude_2F", "mean"), sd=("amplitude_2F", "std"), n=("amplitude_2F", "count"))
        .sort_values("condition_contrast")
    )
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"].clip(lower=1))

    contrasts = summary["condition_contrast"].to_numpy()
    x = np.arange(len(contrasts))
    y = summary["mean"].to_numpy()
    sem = summary["sem"].fillna(0).to_numpy()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, y, yerr=sem, capsize=3,
           color=POST_COLOR, alpha=BAR_ALPHA, linewidth=BAR_LW, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" for c in contrasts])
    ax.set_xlabel("Probe contrast")
    ax.set_ylabel("2F amplitude (a.u.)")
    ax.yaxis.grid(True, linewidth=0.4, color="0.88")
    ax.set_axisbelow(True)
    sns.despine(ax=ax)
    fig.tight_layout()
    out = OUT_DIR / "grand_average_2F_by_contrast.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")


# ── 2. Pre vs post grouped bars ────────────────────────────────────────────────
def plot_prepost_bars() -> None:
    summary = pd.read_csv(DATA_DIR / "coherent_pre_post_summary.csv")
    phases = ["pre_probe", "post_probe"]
    labels = {"pre_probe": "Pre", "post_probe": "Post"}
    colors = {"pre_probe": PRE_COLOR, "post_probe": POST_COLOR}

    contrasts = sorted(summary["condition_contrast"].unique())
    x = np.arange(len(contrasts))
    width = 0.38

    fig, ax = plt.subplots(figsize=(7, 4))
    for idx, phase in enumerate(phases):
        sdf = (
            summary[summary["phase"] == phase]
            .set_index("condition_contrast")
            .reindex(contrasts)
        )
        offset = (idx - 0.5) * width
        ax.bar(
            x + offset,
            sdf["mean_amp_2F"].to_numpy(),
            width,
            yerr=sdf["sem_amp_2F"].fillna(0).to_numpy(),
            capsize=3,
            color=colors[phase],
            alpha=BAR_ALPHA,
            linewidth=BAR_LW,
            edgecolor="white",
            label=labels[phase],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" for c in contrasts])
    ax.set_xlabel("Probe contrast")
    ax.set_ylabel("2F amplitude (a.u.)")
    ax.legend(frameon=False, fontsize=9)
    ax.yaxis.grid(True, linewidth=0.4, color="0.88")
    ax.set_axisbelow(True)
    sns.despine(ax=ax)
    fig.tight_layout()
    out = OUT_DIR / "prepost_2F_by_contrast.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")


# ── 3. Trial delta (amplitude + SNR) ──────────────────────────────────────────
def plot_delta_panels() -> None:
    group_df   = pd.read_csv(DATA_DIR / "trial_delta_2F_group_summary.csv")
    subject_df = pd.read_csv(DATA_DIR / "trial_delta_2F_subject_level.csv")
    contrasts  = sorted(group_df["condition_contrast"].unique())

    def _panel(ax: plt.Axes, delta_col: str, sem_col: str, ylabel: str, color: str) -> None:
        g = group_df.set_index("condition_contrast").reindex(contrasts)
        # group mean ± SEM
        ax.errorbar(
            contrasts,
            g[delta_col].to_numpy(),
            yerr=g[sem_col].fillna(0).to_numpy(),
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=5,
            capsize=3,
            zorder=5,
        )
        ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Probe contrast")
        ax.set_ylabel(ylabel)
        ax.set_xticks(contrasts)
        ax.set_xticklabels([f"{c:g}" for c in contrasts])
        ax.yaxis.grid(True, linewidth=0.4, color="0.88")
        ax.set_axisbelow(True)
        sns.despine(ax=ax)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    _panel(axes[0], "mean_delta_2F",     "sem_delta_2F",     "Post \u2212 pre 2F amplitude (a.u.)", POST_COLOR)
    _panel(axes[1], "mean_delta_snr_2F", "sem_delta_snr_2F", "Post \u2212 pre 2F SNR",              SNR_COLOR)
    axes[0].set_title("Amplitude change", fontsize=10)
    axes[1].set_title("SNR change",       fontsize=10)
    fig.tight_layout()
    out = OUT_DIR / "trial_delta_2F_by_contrast.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    plot_grand_average()
    plot_prepost_bars()
    plot_delta_panels()
