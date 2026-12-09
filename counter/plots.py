"""Cell count plots in the company template style"""

from __future__ import annotations

import math
import os

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from . import style

RC = {
    "font.family": style.PLOT_FONT,
    "font.size": 11,
    "text.color": style.BLACK,
    "axes.labelcolor": style.BLACK,
    "axes.edgecolor": style.GREY,
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.color": style.GREY_LIGHT,
    "grid.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": style.BLACK,
    "ytick.color": style.BLACK,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
}


def palette(n: int) -> list[str]:
    return [style.SERIES[i % len(style.SERIES)] for i in range(n)]


def add_change(df: pd.DataFrame) -> pd.DataFrame:
    """Percent change from the first acquisition of each well (same rule as the CLI)"""
    df = df.copy().reset_index(drop=True)
    first = df.loc[df.groupby("Well")["Hours"].idxmin()].set_index("Well")["Count"].to_dict()
    df["Initial_Count"] = df["Well"].map(first)
    df["Pct_Change"] = np.nan
    mask = df["Initial_Count"] > 0
    df.loc[mask, "Pct_Change"] = (df.loc[mask, "Count"] - df.loc[mask, "Initial_Count"]) \
        / df.loc[mask, "Initial_Count"] * 100
    return df


def _overview(df: pd.DataFrame, y: str, title: str, ylabel: str, path: str) -> None:
    hues = sorted(df["Treatment"].unique())
    fig = Figure(figsize=(11, 6), facecolor="white")
    ax = fig.subplots()
    sns.lineplot(data=df, x="Hours", y=y, hue="Treatment", style="Treatment", hue_order=hues,
                 style_order=hues, palette=palette(len(hues)), markers=True, dashes=False,
                 err_style="bars", seed=0, ax=ax)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ylabel)
    ax.legend(title="Treatment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")


def _facets(df: pd.DataFrame, y: str, title: str, ylabel: str, path: str) -> None:
    treatments = sorted(df["Treatment"].unique())
    cols = min(4, len(treatments))
    rows = math.ceil(len(treatments) / cols)
    fig = Figure(figsize=(4 * cols, 4 * rows + 0.6), facecolor="white")
    axes = np.atleast_1d(fig.subplots(rows, cols, sharex=True, sharey=True, squeeze=False)).ravel()
    for i, (ax, treatment) in enumerate(zip(axes, treatments)):
        part = df[df["Treatment"] == treatment]
        wells = sorted(part["Well"].unique())
        sns.lineplot(data=part, x="Hours", y=y, hue="Well", hue_order=wells,
                     palette=palette(len(wells)), marker="o", ax=ax)
        ax.set_title(treatment, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel(ylabel if i % cols == 0 else "")
        ax.legend(fontsize=8, title=None)
    for ax in axes[len(treatments):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")


def write_plots(per_well: pd.DataFrame, output_dir: str) -> list[str]:
    """Same four file names as the CLI, x axis in hours; returns the paths written"""
    df = add_change(per_well)
    out = []
    with matplotlib.rc_context(RC):
        jobs = [
            (_overview, "Count", "Cell count over time", "Total cell count per well",
             "cell_count_over_time.png"),
            (_overview, "Pct_Change", "Cell count over time, normalized to the first acquisition",
             "Change from the first acquisition (%)", "cell_count_over_time_normalized.png"),
            (_facets, "Count", "Cell count over time per well", "Total cell count",
             "cell_count_per_well_faceted.png"),
            (_facets, "Pct_Change", "Cell count over time per well, normalized to the first acquisition",
             "Change (%)", "cell_count_per_well_faceted_normalized.png"),
        ]
        for draw, y, title, ylabel, name in jobs:
            path = os.path.join(output_dir, name)
            draw(df, y, title, ylabel, path)
            out.append(path)
    return out
