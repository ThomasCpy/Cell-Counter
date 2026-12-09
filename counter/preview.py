"""Test-well preview: model output cached once, detection updated live"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import os
import random
import threading
import time
from collections import defaultdict

import numpy as np
from PIL import Image as PILImage

from . import style
from .engine import FLOOR, candidates, detect, load_image
from .files import Image, well_sort_key
from .qc import display_image

DISPLAY_MAX = 1024
# Each field keeps its probability map in RAM, about 16 MB for 2048 x 2048 images
MAX_FIELDS = 96


def choose_fields(images: list[Image], wells: list[str], per_well: int,
                  acquisitions: list[str] | str | None, seed: int = 0) -> list[Image]:
    """Random fields per well and acquisition; order: well, then acquisition as given, then field"""
    if isinstance(acquisitions, str):
        acquisitions = [acquisitions]
    wanted = list(dict.fromkeys(acquisitions)) if acquisitions else [None]
    rng = random.Random(seed)
    chosen: list[Image] = []
    for well in sorted(set(wells), key=well_sort_key):
        for acq in wanted:
            pool = [im for im in images if im.well == well and (acq is None or im.acquisition == acq)]
            pool.sort(key=lambda im: (im.subfolder, im.field))
            if len(pool) > per_well:
                pool = sorted(rng.sample(pool, per_well), key=lambda im: (im.subfolder, im.field))
            chosen += pool
    return chosen


def _png(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    PILImage.fromarray(rgb).save(buffer, format="PNG", optimize=False)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _resize(gray01: np.ndarray, scale: float) -> np.ndarray:
    img = PILImage.fromarray(np.clip(gray01 * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if scale < 1.0:
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(size, PILImage.Resampling.BILINEAR)
    return np.asarray(img)


def _ramp_lut() -> np.ndarray:
    values = np.linspace(0, 1, 256)
    return (style.AZURE_RAMP(values)[:, :3] * 255).astype(np.uint8)


class Preview:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.fields: list[dict] = []
        self.key: dict = {}
        self._cand: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._lut = _ramp_lut()

    def run(self, fields: list[Image], engine, treatments: dict, key: dict, progress) -> dict:
        stop = getattr(progress, "stop", None)
        started = time.time()
        loaded: list[tuple[Image, np.ndarray]] = []
        total = len(fields)
        order = {id(im): i for i, im in enumerate(fields)}
        progress(0, total, step="Loading images")
        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            for im, raw in zip(fields, pool.map(lambda f: load_image(f.path), fields)):
                if raw is not None:
                    loaded.append((im, raw))
        out: list[dict] = []
        by_shape: dict[tuple, list] = defaultdict(list)
        for im, raw in loaded:
            by_shape[raw.shape].append((im, raw))
        done = 0
        for group in by_shape.values():
            for i in range(0, len(group), 4):
                if stop is not None and stop.is_set():
                    return {"stopped": True}
                part = group[i:i + 4]
                probs, _ = engine.infer([raw for _, raw in part])
                for (im, raw), p in zip(part, probs):
                    scale = min(1.0, DISPLAY_MAX / max(raw.shape))
                    out.append({
                        "image": im,
                        "probs": p.astype(np.float32),
                        "scale": scale,
                        "shape": raw.shape,
                        "bf": _resize(display_image(raw), scale),
                        "prob_png": None,
                        "bf_png": None,
                        "treatment": treatments.get(im.well, "Unknown") if treatments else "Unknown",
                    })
                done += len(part)
                progress(done, total, step="Model")
        out.sort(key=lambda f: order[id(f["image"])])
        with self._lock:
            self.fields = out
            self.key = key
            self._cand = {}
        return {"stopped": False, "fields": len(out), "skipped": total - len(out),
                "seconds": round(time.time() - started, 1), "engine": getattr(engine, "name", "")}

    def clear(self) -> None:
        with self._lock:
            self.fields = []
            self.key = {}
            self._cand = {}

    def _candidates(self, index: int, min_distance: int):
        key = (index, int(min_distance))
        found = self._cand.get(key)
        if found is None:
            found = candidates(self.fields[index]["probs"], min_distance)
            self._cand[key] = found
        return found

    def detect(self, threshold: float, min_distance: int, index: int) -> dict:
        with self._lock:
            fields = list(self.fields)
        if not fields:
            return {"fields": [], "wells": []}
        threshold = float(threshold)
        min_distance = int(min_distance)
        missing = [i for i in range(len(fields)) if (i, min_distance) not in self._cand]
        if missing:
            with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
                results = list(pool.map(lambda i: candidates(fields[i]["probs"], min_distance), missing))
            with self._lock:
                for i, found in zip(missing, results):
                    self._cand[(i, min_distance)] = found
        rows = []
        points: list[list[float]] = []
        for i, field in enumerate(fields):
            if threshold >= FLOOR:
                coords, values = self._candidates(i, min_distance)
                kept = coords[values > threshold]
            else:
                kept = detect(field["probs"], threshold, min_distance)
            im: Image = field["image"]
            rows.append({"index": i, "well": im.well, "field": im.field, "time": im.time,
                         "acquisition": im.acquisition, "subfolder": im.subfolder, "file": im.name,
                         "count": int(len(kept)), "treatment": field["treatment"]})
            if i == index:
                s = field["scale"]
                points = [[round(float(c) * s + s / 2, 1), round(float(r) * s + s / 2, 1)] for r, c in kept]
        # One row per well and acquisition, in field order
        wells: dict[tuple[str, str], dict] = {}
        for row in rows:
            entry = wells.setdefault((row["well"], row["acquisition"]), {
                "well": row["well"], "acquisition": row["acquisition"], "treatment": row["treatment"],
                "fields": 0, "count": 0})
            entry["fields"] += 1
            entry["count"] += row["count"]
        for entry in wells.values():
            entry["mean"] = round(entry["count"] / max(1, entry["fields"]), 1)
        shown = fields[index] if 0 <= index < len(fields) else fields[0]
        h, w = shown["bf"].shape
        return {"fields": rows, "wells": list(wells.values()),
                "points": points, "width": w, "height": h}

    def image(self, index: int, layer: str) -> dict:
        with self._lock:
            if not (0 <= index < len(self.fields)):
                return {"error": "No preview field."}
            field = self.fields[index]
            if layer == "probability":
                if field["prob_png"] is None:
                    probs = _resize(field["probs"], field["scale"])
                    field["prob_png"] = _png(self._lut[probs])
                src = field["prob_png"]
            else:
                if field["bf_png"] is None:
                    field["bf_png"] = _png(np.stack([field["bf"]] * 3, axis=-1))
                src = field["bf_png"]
        h, w = field["bf"].shape
        return {"src": src, "width": w, "height": h}
