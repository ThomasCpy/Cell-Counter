"""File locations for a source run and for the built app"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Cell Counter"
SOURCE_ROOT = Path(__file__).resolve().parent.parent


def frozen() -> bool:
    return getattr(sys, "frozen", False)


def bundled(*parts: str) -> Path:
    """File that ships with the program (inside _internal when built)"""
    base = getattr(sys, "_MEIPASS", None)
    root = Path(base) if base else SOURCE_ROOT
    return root.joinpath(*parts)


def app_dir() -> Path:
    """Folder of the exe when built, repository root from source"""
    return Path(sys.executable).resolve().parent if frozen() else SOURCE_ROOT


def model_dirs() -> list[Path]:
    root = app_dir()
    return [root / "models", root]


def user_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    folder = Path(base) / APP_NAME
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def default_output_root() -> Path:
    return Path.home() / "Documents" / "Cell Counter results"
