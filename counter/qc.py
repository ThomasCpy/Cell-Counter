"""QC overlay image per sampled field"""

from __future__ import annotations

import os

import numpy as np
from matplotlib.figure import Figure

from . import style

# Display only: the model input and the counts do not use this
CLAHE_CLIP = 0.01


def display_image(raw: np.ndarray) -> np.ndarray:
    """Raw brightfield with a percentile stretch and CLAHE, values 0 to 1"""
    from skimage import exposure

    low, high = np.percentile(raw, (0.5, 99.5))
    if high <= low:
        return np.zeros_like(raw, dtype=np.float32)
    stretched = np.clip((raw - low) / (high - low), 0.0, 1.0)
    return exposure.equalize_adapthist(stretched, clip_limit=CLAHE_CLIP).astype(np.float32)


def save_overlay(qc_dir: str, name: str, raw: np.ndarray, probs: np.ndarray,
                 coords: np.ndarray, caption: str) -> str:
    """Three panels: brightfield (CLAHE), model output, detections"""
    stem, _ = os.path.splitext(name)
    shown_bf = display_image(raw)
    fig = Figure(figsize=(16, 6.4), facecolor="white")
    axes = fig.subplots(1, 3)
    count = len(coords)

    axes[0].imshow(shown_bf, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Brightfield, CLAHE", fontproperties=style.sora("semibold", 14),
                      color=style.INK, loc="left")

    shown = axes[1].imshow(probs, cmap=style.AZURE_RAMP, vmin=0, vmax=1)
    axes[1].set_title("Model output, probability", fontproperties=style.sora("semibold", 14), color=style.INK, loc="left")
    bar = fig.colorbar(shown, cax=axes[1].inset_axes([1.03, 0.0, 0.035, 1.0]), ticks=[0, 0.5, 1])
    bar.outline.set_edgecolor(style.LINE)
    bar.ax.tick_params(colors=style.SLATE, labelsize=10)
    for label in bar.ax.get_yticklabels():
        label.set_fontproperties(style.sora("regular", 10))

    axes[2].imshow(shown_bf, cmap="gray", vmin=0, vmax=1)
    if count:
        size = max(10.0, 30000.0 / max(raw.shape))
        axes[2].scatter(coords[:, 1], coords[:, 0], s=size, facecolors="none",
                        edgecolors=style.AZURE, linewidths=1.1)
    axes[2].set_title(f"Detections, n = {count}", fontproperties=style.sora("semibold", 14),
                      color=style.INK, loc="left")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(style.LINE)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.16)
    fig.text(0.01, 0.025, caption, fontproperties=style.sora("regular", 11), color=style.SLATE)
    path = os.path.join(qc_dir, f"{stem}_overlay.png")
    fig.savefig(path, facecolor="white")
    return path
