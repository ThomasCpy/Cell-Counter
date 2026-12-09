"""Input scan: wells, fields, channels and acquisitions from file names and TIFF tags"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections import defaultdict
from dataclasses import dataclass

# Rows A-P (96 and 384 wells), field of any width, channel index from 0
PATTERN = re.compile(r"(?:t(\d{3}))?([A-P]\d{2})f(\d+)d(\d)", re.IGNORECASE)
TIFF = (".tif", ".tiff")
# HCS Studio plate name: yyMMddHHmm plus a 2-digit scan number, e.g. localhost241119080002
PREFIX_TIME = re.compile(r"(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})\d{2}$")
# Cellomics private tag: acquisition time as .NET ticks (low word signed, high word)
TAG_TIME = 1009
TIME_SAMPLES = 8


@dataclass(frozen=True)
class Image:
    path: str
    root: int
    subfolder: str
    prefix: str
    well: str
    field: str
    time: int
    channel: int

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def acquisition(self) -> str:
        return f"{self.root}|{self.subfolder}|{self.prefix}|{self.time}"


def parse(name: str) -> tuple[int, str, str, int, str] | None:
    match = PATTERN.search(name)
    if not match:
        return None
    time_str, well, field, channel = match.groups()
    prefix = name[:match.start()].rstrip("_- ")
    return (int(time_str) if time_str else 0), well.upper(), field, int(channel), prefix


def well_sort_key(well: str) -> tuple[int, int]:
    return ord(well[0]) - 65, int(well[1:])


def prefix_time(prefix: str) -> dt.datetime | None:
    match = PREFIX_TIME.search(prefix)
    if not match:
        return None
    yy, mo, dd, hh, mi = (int(g) for g in match.groups())
    try:
        return dt.datetime(2000 + yy, mo, dd, hh, mi)
    except ValueError:
        return None


def image_time(path: str) -> dt.datetime | None:
    """Acquisition time from a Cellomics TIFF, None for other files"""
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            maker = f"{tags.get('Make').value if tags.get('Make') else ''} " \
                    f"{tags.get('Model').value if tags.get('Model') else ''}"
            tag = tags.get(TAG_TIME)
            if tag is None or not re.search(r"cellomics|thermo", maker, re.IGNORECASE):
                return None
            low, high = tag.value
        ticks = (int(high) << 32) | (int(low) & 0xFFFFFFFF)
        when = dt.datetime(1, 1, 1) + dt.timedelta(microseconds=ticks // 10)
        return when if 1990 <= when.year <= 2100 else None
    except Exception:
        return None


def _spread(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


class Inventory:
    def __init__(self, roots: list[str], images: list[Image], unmatched: int, tiff_count: int,
                 missing: list[str], duplicates: int):
        self.roots = roots
        self.images = images
        self.unmatched = unmatched
        self.tiff_count = tiff_count
        self.missing = missing
        self.duplicates = duplicates
        self.times: dict[str, tuple[dt.datetime | None, str]] = {}

    @property
    def folder(self) -> str:
        return "; ".join(self.roots)

    def channel(self, channel: int) -> list[Image]:
        return [im for im in self.images if im.channel == channel]

    def read_times(self, should_stop=None) -> None:
        """Earliest sampled image time per acquisition, else the plate name time"""
        groups: dict[str, list[Image]] = defaultdict(list)
        first_t: dict[tuple, int] = {}
        for im in self.images:
            groups[im.acquisition].append(im)
            run = (im.root, im.subfolder, im.prefix)
            first_t[run] = min(first_t.get(run, im.time), im.time)
        for key, members in groups.items():
            if should_stop and should_stop():
                return
            found = [t for t in (image_time(im.path) for im in _spread(members, TIME_SAMPLES)) if t]
            first = members[0]
            if found:
                self.times[key] = (min(found), "image")
            elif first.time == first_t[(first.root, first.subfolder, first.prefix)]:
                # Plate name holds the run start: correct for the first t of the run only
                when = prefix_time(first.prefix)
                self.times[key] = (when, "name") if when else (None, "")
            else:
                self.times[key] = (None, "")

    def acquisitions(self, channel: int) -> list[dict]:
        groups: dict[str, list[Image]] = defaultdict(list)
        for im in self.images:
            groups[im.acquisition].append(im)
        out = []
        for key, members in groups.items():
            selected = [im for im in members if im.channel == channel]
            first = members[0]
            when, source = self.times.get(key, (None, ""))
            out.append({
                "id": key,
                "root": first.root,
                "root_name": os.path.basename(os.path.normpath(self.roots[first.root])),
                "subfolder": first.subfolder,
                "prefix": first.prefix or "no plate name",
                "t": first.time,
                "images": len(selected),
                "wells": len({im.well for im in selected}),
                "detected": when.isoformat(timespec="seconds") if when else "",
                "source": source,
            })
        out.sort(key=lambda a: (a["detected"] or "9999", a["root"], a["subfolder"], a["prefix"], a["t"]))
        return out

    def summary(self, channel: int) -> dict:
        channels: dict[int, int] = defaultdict(int)
        for im in self.images:
            channels[im.channel] += 1
        selected = self.channel(channel)
        wells: dict[str, dict] = {}
        for im in selected:
            entry = wells.setdefault(im.well, {"fields": set(), "images": 0})
            entry["fields"].add((im.acquisition, im.field))
            entry["images"] += 1
        acquisitions = self.acquisitions(channel)
        per_acq = [a for a in acquisitions if a["images"]]
        rows = max((ord(w[0]) - 65 for w in wells), default=0) + 1
        cols = max((int(w[1:]) for w in wells), default=0)
        plate = 384 if rows > 8 or cols > 12 else 96
        field_counts = []
        for w, v in wells.items():
            per = defaultdict(int)
            for acq, _field in v["fields"]:
                per[acq] += 1
            field_counts += list(per.values())
        return {
            "folders": self.roots,
            "missing": self.missing,
            "duplicates": self.duplicates,
            "tiff_count": self.tiff_count,
            "unmatched": self.unmatched,
            "channels": [{"channel": c, "images": n} for c, n in sorted(channels.items())],
            "channel": channel,
            "images": len(selected),
            "plate": plate,
            "wells": [{"well": w, "images": v["images"]}
                      for w, v in sorted(wells.items(), key=lambda kv: well_sort_key(kv[0]))],
            "fields_min": min(field_counts, default=0),
            "fields_max": max(field_counts, default=0),
            "acquisitions": per_acq,
        }


def scan(folders: list[str] | str, should_stop=None, read_times: bool = True) -> Inventory:
    roots = [folders] if isinstance(folders, str) else list(folders)
    images: list[Image] = []
    seen: set[str] = set()
    unmatched = tiff_count = duplicates = 0
    missing = [r for r in roots if not os.path.isdir(r)]
    for index, folder in enumerate(roots):
        if folder in missing:
            continue
        for root, _dirs, files in os.walk(folder):
            if should_stop and should_stop():
                break
            rel = os.path.relpath(root, folder)
            subfolder = "" if rel == "." else rel
            for name in files:
                if not name.lower().endswith(TIFF):
                    continue
                path = os.path.join(root, name)
                key = os.path.normcase(os.path.realpath(path))
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                tiff_count += 1
                parsed = parse(name)
                if parsed is None:
                    unmatched += 1
                    continue
                time_idx, well, field, channel, prefix = parsed
                images.append(Image(path, index, subfolder, prefix, well, field, time_idx, channel))
    images.sort(key=lambda im: (im.root, im.subfolder, im.prefix, im.time, well_sort_key(im.well),
                                im.field, im.channel))
    inventory = Inventory(roots, images, unmatched, tiff_count, missing, duplicates)
    if read_times:
        inventory.read_times(should_stop)
    return inventory
