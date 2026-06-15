#!/usr/bin/env python3
"""Clean, summarize, plot, and test PsychoPy adaptation data."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns


TARGET_CONTRAST = 0.4
CONDITION_ORDER = ["luminance", "L-M", "s_cone"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("psychopy/data"),
        help="Directory containing approved *_testAdapt3_*.csv files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("psychopy/figures/psychophysics_boxplot.png"),
        help="Output path for the summary plot",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not open the plot window")
    return parser.parse_args()


def condition_labels(df: pd.DataFrame, prefix: str = "") -> np.ndarray:
    conditions = [
        (df[f"{prefix}Lcomp"] == 1) & (df[f"{prefix}Mcomp"] == 1) & (df[f"{prefix}Scomp"] == 1),
        (df[f"{prefix}Lcomp"] == 1) & (df[f"{prefix}Mcomp"] == -1) & (df[f"{prefix}Scomp"] == 0),
        (df[f"{prefix}Lcomp"] == 0) & (df[f"{prefix}Mcomp"] == 0) & (df[f"{prefix}Scomp"] == 1),
    ]
    return np.select(conditions, CONDITION_ORDER, default="unknown")


def parse_match_contrast(value: object) -> float:
    parsed = ast.literal_eval(str(value))
    if isinstance(parsed, (list, tuple, np.ndarray)):
        return float(parsed[0])
    return float(parsed)


def load_grouped_data(data_dir: Path) -> pd.DataFrame:
    data_files = sorted(data_dir.glob("*_testAdapt3_*.csv"))
    if not data_files:
        raise SystemExit(
            f"No *_testAdapt3_*.csv files found in {data_dir}. "
            "Participant data are intentionally excluded from this repository."
        )

    cleaned = []
    selected_columns = [
        "participant",
        "Adapt_Lcomp",
        "Adapt_Mcomp",
        "Adapt_Scomp",
        "Lcomp",
        "Mcomp",
        "Scomp",
        "finalMatchCont",
    ]
    for data_file in data_files:
        df = pd.read_csv(data_file)
        missing = sorted(set(selected_columns) - set(df.columns))
        if missing:
            raise SystemExit(f"{data_file} is missing required columns: {', '.join(missing)}")

        clean_df = df[selected_columns].copy()
        clean_df["adapt"] = condition_labels(clean_df, "Adapt_")
        clean_df["test"] = condition_labels(clean_df)
        clean_df = clean_df.dropna(subset=["finalMatchCont"])
        clean_df["finalMatchCont"] = clean_df["finalMatchCont"].map(parse_match_contrast)
        cleaned.append(clean_df[["participant", "adapt", "test", "finalMatchCont"]])

    combined = pd.concat(cleaned, ignore_index=True)
    grouped = (
        combined.groupby(["participant", "adapt", "test"], as_index=False)["finalMatchCont"]
        .mean()
    )
    grouped["contrastDiff"] = grouped["finalMatchCont"] - TARGET_CONTRAST
    return grouped


def save_plot(grouped: pd.DataFrame, output: Path, show: bool) -> None:
    palette = {
        "luminance": "#888888",
        "L-M": "#c05050",
        "s_cone": "#4a72b0",
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=grouped,
        x="test",
        y="contrastDiff",
        hue="adapt",
        order=CONDITION_ORDER,
        hue_order=CONDITION_ORDER,
        palette=palette,
        width=0.45,
        linewidth=0.9,
        flierprops={
            "marker": "o",
            "markersize": 3,
            "linestyle": "none",
            "markerfacecolor": "none",
            "markeredgewidth": 0.7,
        },
        notch=True,
        saturation=0.6,
        ax=ax,
    )
    ax.axhline(y=0, color="0.3", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Contrast Difference")
    ax.set_xlabel("Test Condition")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Luminance", "L-M", "S"])
    ax.get_legend().set_visible(False)
    sns.despine(ax=ax)
    fig.tight_layout()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def run_statistics(grouped: pd.DataFrame) -> None:
    aov = pg.rm_anova(
        dv="contrastDiff",
        within=["adapt", "test"],
        subject="participant",
        data=grouped,
        detailed=True,
    )
    print("ANOVA")
    print(aov)

    helmert = []
    for test_level in grouped["test"].unique():
        pivot = grouped[grouped["test"] == test_level].pivot(
            index="participant",
            columns="adapt",
            values="finalMatchCont",
        )
        for adapt_level in pivot.columns:
            others = [column for column in pivot.columns if column != adapt_level]
            contrast = pg.ttest(pivot[adapt_level] - pivot[others].mean(axis=1), 0)
            contrast["test"] = test_level
            contrast["adapt"] = adapt_level
            helmert.append(contrast)

    contrasts = pd.concat(helmert, ignore_index=True)
    p_value_column = "p_val" if "p_val" in contrasts.columns else "p-val"
    contrasts["p-corr"] = pg.multicomp(contrasts[p_value_column].values, method="fdr_bh")[1]
    print("Helmert")
    print(contrasts)

    ttests = []
    grouped = grouped.assign(condition=grouped["adapt"] + "_" + grouped["test"])
    for condition, subset in grouped.groupby("condition"):
        result = pg.ttest(subset["contrastDiff"], 0, alternative="less")
        result["condition"] = condition
        ttests.append(result)
    print("t-tests")
    print(pd.concat(ttests, ignore_index=True))


def main() -> None:
    args = parse_args()
    grouped = load_grouped_data(args.data_dir)
    save_plot(grouped, args.output, show=not args.no_show)
    run_statistics(grouped)


if __name__ == "__main__":
    main()
