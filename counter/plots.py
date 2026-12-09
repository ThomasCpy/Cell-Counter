"""Cell count plots in the company template style"""

from __future__ import annotations

import math
import os
import re

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from . import style

# 300 dpi: also keeps Calibri text above the pixel sizes that matplotlib 3.11 draws blank
DPI = 300
WELL_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LEGEND_ROWS = 16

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


def natural(text: str) -> list:
    """Sort key with numbers as values: 0.1uM, 1uM, 10uM"""
    return [(0, float(p), "") if re.fullmatch(r"\d+(?:\.\d+)?", p) else (1, 0.0, p.lower())
            for p in re.findall(r"\d+(?:\.\d+)?|\D+", str(text))]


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
    hues = sorted(df["Treatment"].unique(), key=natural)
    fig = Figure(figsize=(11, 6), facecolor="white")
    ax = fig.subplots()
    sns.lineplot(data=df, x="Hours", y=y, hue="Treatment", style="Treatment", hue_order=hues,
                 style_order=hues, palette=palette(len(hues)), markers=True, dashes=False,
                 err_style="bars", seed=0, ax=ax)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ylabel)
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), title="Treatment",
                    ncol=math.ceil(len(hues) / LEGEND_ROWS))
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")


def _facets(df: pd.DataFrame, y: str, title: str, ylabel: str, path: str) -> None:
    treatments = sorted(df["Treatment"].unique(), key=natural)
    cols = min(4, len(treatments))
    rows = math.ceil(len(treatments) / cols)
    fig = Figure(figsize=(4 * cols, 4 * rows + 0.6), facecolor="white")
    axes = np.atleast_1d(fig.subplots(rows, cols, sharex=True, sharey=True, squeeze=False)).ravel()
    for i, (ax, treatment) in enumerate(zip(axes, treatments)):
        part = df[df["Treatment"] == treatment]
        wells = sorted(part["Well"].unique(), key=natural)
        # Colour and marker together keep up to 48 wells apart
        markers = [WELL_MARKERS[(k // len(style.SERIES)) % len(WELL_MARKERS)] for k in range(len(wells))]
        sns.lineplot(data=part, x="Hours", y=y, hue="Well", hue_order=wells, style="Well", style_order=wells,
                     palette=palette(len(wells)), markers=markers, dashes=False, ax=ax)
        ax.set_title(treatment, loc="left", fontsize=11, fontweight="bold")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Time (h)" if i + cols >= len(treatments) else "")
        ax.xaxis.label.set_visible(True)
        ax.set_ylabel(ylabel if i % cols == 0 else "")
        sns.move_legend(ax, "best", title=None, fontsize=8, ncol=math.ceil(len(wells) / LEGEND_ROWS),
                        handlelength=1.6)
    for ax in axes[len(treatments):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")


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
