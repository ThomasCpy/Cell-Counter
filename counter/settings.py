"""Persisted user settings, safe with more than one app window"""

from __future__ import annotations

import json
import os
import threading
import time

from .paths import user_dir

DEFAULTS = {
    "theme": "light",
    "input_dirs": [],
    "timing": {},
    "output_dir": "",
    "tecan_path": "",
    "model_path": "",
    "device": "gpu",
    "channel": 0,
    "threshold": 0.5,
    "min_distance": 5,
    "qc_per_well": 10,
    "preview_fields": 3,
    "batch_size": 0,
    "loader_threads": 0,
}

# Per plate: the user sets them for each run, so they are not stored
SESSION_ONLY = ("input_dirs", "output_dir", "timing")

TRIES = 6

_lock = threading.Lock()


def _file():
    return user_dir() / "settings.json"


def _read() -> dict | None:
    """Stored values; None when the file stays locked by a second app window"""
    for attempt in range(TRIES):
        try:
            stored = json.loads(_file().read_text(encoding="utf-8"))
            return stored if isinstance(stored, dict) else {}
        except FileNotFoundError:
            return {}
        except PermissionError:
            time.sleep(0.03 * (attempt + 1))
        except (OSError, ValueError):
            return {}
    return None


def _kept(values: dict | None) -> dict:
    return {k: v for k, v in (values or {}).items() if k in DEFAULTS and k not in SESSION_ONLY}


def load() -> dict:
    data = dict(DEFAULTS)
    data.update(_kept(_read()))
    return data


def save(partial: dict) -> dict:
    with _lock:
        stored = _read()
        data = dict(DEFAULTS)
        data.update(_kept(stored))
        data.update({k: v for k, v in (partial or {}).items() if k in DEFAULTS})
        if stored is None:
            return data  # file locked: keep the stored values, do not write defaults over them
        # Temporary file, then replace: the other window never reads a half-written file
        target = _file()
        temp = target.with_name(f"settings.{os.getpid()}.tmp")
        try:
            temp.write_text(json.dumps(_kept(data), indent=1), encoding="utf-8")
            for attempt in range(TRIES):
                try:
                    os.replace(temp, target)
                    break
                except PermissionError:
                    time.sleep(0.03 * (attempt + 1))
        except OSError:
            pass
        finally:
            temp.unlink(missing_ok=True)
        return data
