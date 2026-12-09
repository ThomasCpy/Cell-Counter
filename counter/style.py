"""Colours and fonts for files written to the output folder"""

from __future__ import annotations

import threading

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .paths import bundled  # noqa: E402

# QC images: SPICA art direction
INK = "#0B1B2B"
SLATE = "#5B6B7C"
LINE = "#E3EBF3"
AZURE = "#00B2FF"
AZURE_DEEP = "#0077CC"
AZURE_RAMP = LinearSegmentedColormap.from_list(
    "azure", ["#F5FAFF", "#99DEFF", "#4DC9FF", "#00B2FF", "#0077CC"])

# Count plots: company template (theme Custom 15), Calibri
BLACK = "#000000"
GREY_LIGHT = "#F5F5F5"
GREY = "#7F7F7F"
BLOOD_ORANGE = "#EC5046"
ORANGE = "#F19C49"
YELLOW = "#FFBF3F"
DARK_TEAL = "#115E67"
SERIES = [DARK_TEAL, BLOOD_ORANGE, ORANGE, YELLOW, BLACK, GREY]
PLOT_FONT = ["Calibri", "Arial", "DejaVu Sans"]

_lock = threading.Lock()
_sora: dict[str, font_manager.FontProperties] = {}


def sora(weight: str = "regular", size: float = 12) -> font_manager.FontProperties:
    """Sora from counter/assets/fonts, DejaVu Sans when the file is missing"""
    with _lock:
        if weight not in _sora:
            name = "Sora-SemiBold.ttf" if weight == "semibold" else "Sora-Regular.ttf"
            path = bundled("counter", "assets", "fonts", name)
            if path.exists():
                _sora[weight] = font_manager.FontProperties(fname=str(path))
            else:
                _sora[weight] = font_manager.FontProperties(
                    family="DejaVu Sans", weight="semibold" if weight == "semibold" else "normal")
        props = _sora[weight].copy()
    props.set_size(size)
    return props
