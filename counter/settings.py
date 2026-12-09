"""Persisted user settings"""

from __future__ import annotations

import json
import threading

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

_lock = threading.Lock()


def _file():
    return user_dir() / "settings.json"


def load() -> dict:
    data = dict(DEFAULTS)
    try:
        stored = json.loads(_file().read_text(encoding="utf-8"))
        data.update({k: v for k, v in stored.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return data


def save(partial: dict) -> dict:
    with _lock:
        data = load()
        data.update({k: v for k, v in (partial or {}).items() if k in DEFAULTS})
        try:
            _file().write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass
        return data
