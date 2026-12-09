"""Full analysis: GPU batches, threaded loading and peak detection, data and QC files"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

from . import qc
from .engine import detect, load_image
from .files import Image, well_sort_key
from .timing import labels

WORKBOOK = "cell_counts.xlsx"


@dataclass
class Options:
    threshold: float
    min_distance: int
    channel: int
    qc_per_well: int
    loader_threads: int = 0
    # Acquisition id: {"hours", "prefix", "t", "root_name", "subfolder", "include"}
    acquisitions: dict[str, dict] = field(default_factory=dict)


def qc_sample(images: list[Image], per_well: int, seed: int = 0) -> set[str]:
    """Random fields per well, same rule as the CLI (seed 0)"""
    if per_well <= 0:
        return set()
    by_well: dict[str, list[str]] = defaultdict(list)
    for im in images:
        by_well[im.well].append(im.path)
    rng = random.Random(seed)
    chosen: set[str] = set()
    for well in sorted(by_well, key=well_sort_key):
        paths = by_well[well]
        chosen.update(rng.sample(paths, min(per_well, len(paths))))
    return chosen


def per_well_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    keys = ["Acquisition", "Folder", "Subfolder", "Run", "Time point", "Time (h)", "Well", "Treatment"]
    out = df.groupby(keys, dropna=False).agg(Fields=("Cells", "size"), Cells=("Cells", "sum")).reset_index()
    out["Mean per field"] = (out["Cells"] / out["Fields"]).round(1)
    out["_row"] = out["Well"].map(lambda w: well_sort_key(w))
    out = out.sort_values(["Time (h)", "Folder", "Subfolder", "Run", "Time point", "_row"]).drop(columns="_row")
    return out


def write_workbook(rows: list[dict], output_dir: str, column_labels: dict[str, str]) -> str:
    """cell_counts.xlsx: Per well, Per field, Wide"""
    per_well = per_well_table(rows)
    per_field = pd.DataFrame(rows)[["Folder", "Subfolder", "Run", "Time point", "Time (h)", "Well",
                                    "Field", "Treatment", "Cells", "File"]]
    per_field = per_field.assign(_row=per_field["Well"].map(well_sort_key)).sort_values(
        ["Time (h)", "Folder", "Subfolder", "Run", "Time point", "_row", "Field"]).drop(columns="_row")
    order = list(dict.fromkeys(per_well["Acquisition"]))
    wide = per_well.assign(Column=per_well["Acquisition"].map(column_labels)).pivot_table(
        index=["Well", "Treatment"], columns="Column", values="Cells", aggfunc="sum")
    wide = wide[[column_labels[a] for a in order if column_labels.get(a) in wide.columns]].reset_index()
    wide = wide.assign(_row=wide["Well"].map(well_sort_key)).sort_values("_row").drop(columns="_row")
    wide.columns.name = None
    path = os.path.join(output_dir, WORKBOOK)
    with pd.ExcelWriter(path) as writer:
        per_well.drop(columns="Acquisition").to_excel(writer, sheet_name="Per well", index=False)
        per_field.to_excel(writer, sheet_name="Per field", index=False)
        wide.to_excel(writer, sheet_name="Wide", index=False)
    return path


def run(images: list[Image], engine, opts: Options, output_dir: str,
        treatments: dict[str, str], progress, meta: dict | None = None) -> dict:
    stop = getattr(progress, "stop", None)
    started = time.time()
    acq = opts.acquisitions
    if acq:
        images = [im for im in images if acq.get(im.acquisition, {}).get("include", True)]
    total = len(images)
    os.makedirs(output_dir, exist_ok=True)
    qc_dir = os.path.join(output_dir, "QC")
    qc_set = qc_sample(images, opts.qc_per_well)
    if qc_set:
        os.makedirs(qc_dir, exist_ok=True)

    threads = opts.loader_threads or (os.cpu_count() or 4)
    loader = concurrent.futures.ThreadPoolExecutor(max_workers=threads)
    post = concurrent.futures.ThreadPoolExecutor(max_workers=threads)
    post_futures: list[concurrent.futures.Future] = []
    unreadable: list[str] = []
    state = {"done": 0, "well": "", "batch": 0, "acquisition": ""}
    # Live plate map: cells and fields per acquisition and well, counted so far
    live_lock = threading.Lock()
    live_counts: dict[str, dict[str, int]] = defaultdict(dict)
    live_fields: dict[str, dict[str, int]] = defaultdict(dict)

    def treatment(well: str) -> str:
        return treatments.get(well, "Unknown") if treatments else "Unknown"

    def hours(im: Image):
        value = acq.get(im.acquisition, {}).get("hours")
        return float(value) if value is not None else float(im.time)

    def postprocess(im: Image, probs, raw) -> dict:
        coords = detect(probs, opts.threshold, opts.min_distance)
        h = hours(im)
        if raw is not None:
            caption = (f"{im.name}   well {im.well}   field {im.field}   {h:g} h   "
                       f"threshold {opts.threshold:.2f}   minimum distance {opts.min_distance} px")
            qc.save_overlay(qc_dir, im.name, raw, probs, coords, caption)
        info = acq.get(im.acquisition, {})
        with live_lock:
            wells = live_counts[im.acquisition]
            wells[im.well] = wells.get(im.well, 0) + int(len(coords))
            fields = live_fields[im.acquisition]
            fields[im.well] = fields.get(im.well, 0) + 1
        return {"Acquisition": im.acquisition, "Folder": info.get("root_name", ""),
                "Subfolder": im.subfolder, "Run": im.prefix, "Time point": im.time, "Time (h)": h,
                "Well": im.well, "Field": im.field, "Treatment": treatment(im.well),
                "Cells": int(len(coords)), "File": im.name}

    def report() -> None:
        elapsed = max(1e-6, time.time() - started)
        with live_lock:
            live = {"counts": {a: dict(w) for a, w in live_counts.items()},
                    "fields": {a: dict(w) for a, w in live_fields.items()}}
        progress(state["done"], total, step="Counting" if state["done"] else "Reading images",
                 well=state["well"], acquisition=state["acquisition"], batch=state["batch"],
                 rate=round(state["done"] / elapsed, 2), unreadable=len(unreadable), live=live)

    max_pending = threads * 4

    def flush(bucket: list[tuple[Image, object]]) -> None:
        if not bucket:
            return
        probs, _zscored = engine.infer([raw for _, raw in bucket])
        for i, (im, raw) in enumerate(bucket):
            keep = raw if im.path in qc_set else None
            post_futures.append(post.submit(postprocess, im, probs[i].copy(), keep))
        del probs, _zscored
        # Limit queued maps in RAM when the GPU is faster than peak detection
        open_futures = [f for f in post_futures[-max_pending * 2:] if not f.done()]
        while len(open_futures) > max_pending:
            concurrent.futures.wait(open_futures, return_when=concurrent.futures.FIRST_COMPLETED)
            open_futures = [f for f in open_futures if not f.done()]
        state["done"] += len(bucket)
        state["well"] = bucket[-1][0].well
        state["acquisition"] = bucket[-1][0].acquisition
        state["batch"] = engine.batch_for(bucket[0][1].shape)
        report()

    def load(im: Image):
        return im, load_image(im.path)

    stopped = False
    try:
        report()
        pending = iter(images)
        inflight: deque = deque()
        for _ in range(threads * 2 + 8):
            nxt = next(pending, None)
            if nxt is None:
                break
            inflight.append(loader.submit(load, nxt))
        buckets: dict[tuple, list] = defaultdict(list)
        while inflight:
            if stop is not None and stop.is_set():
                stopped = True
                break
            im, raw = inflight.popleft().result()
            nxt = next(pending, None)
            if nxt is not None:
                inflight.append(loader.submit(load, nxt))
            if raw is None:
                unreadable.append(im.name)
                state["done"] += 1
                continue
            bucket = buckets[raw.shape]
            bucket.append((im, raw))
            if len(bucket) >= max(engine.batch_for(raw.shape), 1) * 2:
                flush(bucket)
                buckets[raw.shape] = []
        if not stopped:
            for bucket in buckets.values():
                flush(bucket)
    finally:
        loader.shutdown(wait=False, cancel_futures=True)

    rows = [f.result() for f in post_futures]
    post.shutdown()
    seconds = round(time.time() - started, 1)
    report()

    if stopped:
        return {"stopped": True, "done": state["done"], "total": total, "seconds": seconds,
                "files": [], "output_dir": output_dir}

    hours_of: dict[str, float] = {}
    for r in rows:
        hours_of.setdefault(r["Acquisition"], r["Time (h)"])
    acq_rows = [{"id": a, "include": True, "hours": hours_of[a],
                 "prefix": acq.get(a, {}).get("prefix", ""), "t": acq.get(a, {}).get("t", 0)}
                for a in sorted(hours_of, key=lambda a: (hours_of[a], a))]
    column_labels = labels(acq_rows)

    files: list[str] = []
    plots = False
    if rows:
        files.append(write_workbook(rows, output_dir, column_labels))
        table = per_well_table(rows)
        if table["Time (h)"].nunique() > 1:
            from .plots import write_plots
            files += write_plots(table.rename(columns={"Cells": "Count", "Time (h)": "Hours"}), output_dir)
            plots = True

    record = {
        "app": "Cell Counter",
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": seconds,
        "images": total,
        "counted": len(rows),
        "unreadable": unreadable,
        "engine": getattr(engine, "name", ""),
        "threshold": opts.threshold,
        "min_distance": opts.min_distance,
        "brightfield_channel": opts.channel,
        "qc_per_well": opts.qc_per_well,
        "acquisitions": [{"id": a["id"], "time_h": a["hours"], **{k: acq.get(a["id"], {}).get(k) for k in
                          ("root_name", "subfolder", "prefix", "t", "detected", "hours_source")}}
                         for a in acq_rows],
        **(meta or {}),
    }
    settings_path = os.path.join(output_dir, "run_settings.json")
    with open(settings_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    files.append(settings_path)

    wells: dict[str, dict] = {}
    for row in rows:
        entry = wells.setdefault(row["Well"], {"well": row["Well"], "treatment": row["Treatment"],
                                               "fields": 0, "counts": defaultdict(int)})
        entry["fields"] += 1
        entry["counts"][row["Acquisition"]] += row["Cells"]
    return {
        "stopped": False,
        "done": state["done"],
        "total": total,
        "counted": len(rows),
        "unreadable": len(unreadable),
        "seconds": seconds,
        "rate": round(len(rows) / max(seconds, 1e-6), 2),
        "engine": getattr(engine, "name", ""),
        "output_dir": output_dir,
        "qc_dir": qc_dir if qc_set else "",
        "qc_images": len(qc_set),
        "files": files,
        "acquisitions": [{"id": a["id"], "label": column_labels[a["id"]], "hours": a["hours"]} for a in acq_rows],
        "wells": [{"well": w, "treatment": e["treatment"], "fields": e["fields"], "counts": dict(e["counts"])}
                  for w, e in sorted(wells.items(), key=lambda kv: well_sort_key(kv[0]))],
        "plots": plots,
    }
