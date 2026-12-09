"""Tests for the app engine: python -m unittest discover -s tests"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from counter.engine import FLOOR, candidates, detect, list_models  # noqa: E402
from counter.files import image_time, parse, prefix_time, scan  # noqa: E402
from counter.timing import labels, resolve  # noqa: E402

MODEL = next((p for p in sorted(ROOT.glob("*.pth"))), None)
try:
    import openpyxl  # noqa: F401
    EXCEL = True
except ImportError:
    EXCEL = False

RUN_1 = "localhost241119080001"
RUN_2 = "localhost241120090002"


def blobs(shape=(256, 256), n=40, seed=0, sigma=3.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    img = np.zeros(shape, np.float32)
    for _ in range(n):
        y, x = rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
        amp = rng.uniform(0.2, 1.0)
        img = np.maximum(img, amp * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2)))
    return (img + rng.uniform(0, 0.02, shape)).astype(np.float32)


def cellomics_tags(when: dt.datetime) -> list:
    ticks = int((when - dt.datetime(1, 1, 1)).total_seconds() * 10_000_000)
    low = ticks & 0xFFFFFFFF
    low = low - (1 << 32) if low >= 1 << 31 else low
    return [(271, "s", 0, "Thermo Fisher Scientific, Inc", True),
            (272, "s", 0, "Cellomics HCS Reader", True),
            (1009, "i", 2, (low, ticks >> 32), True)]


def write_plate(folder: Path, runs=((RUN_1, None), (RUN_2, None)), wells=("B02", "C04"), fields=2,
                size=256, times=(0,)) -> None:
    """Two runs with the same well names; times=(1, 2) adds t001, t002 to the names"""
    import tifffile
    rng = np.random.default_rng(1)
    for run, when in runs:
        for t in times:
            tpart = f"t{t:03d}" if t else ""
            for well in wells:
                for f in range(fields):
                    for ch in (0, 1):
                        img = (blobs((size, size), n=30, seed=int(rng.integers(1e6))) * 30000).astype(np.uint16)
                        extra = cellomics_tags(when + dt.timedelta(hours=t)) if when else []
                        tifffile.imwrite(folder / f"{run}_{tpart}{well}f{f:02d}d{ch}.TIFF", img, extratags=extra)
    (folder / "notes.tif").write_bytes(b"")


class FileNames(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("x_t001C04f25d0.TIFF"), (1, "C04", "25", 0, "x"))
        self.assertEqual(parse("x_P24f100d1.tif"), (0, "P24", "100", 1, "x"))
        self.assertEqual(parse(f"{RUN_1}_c04f0d0.tif"), (0, "C04", "0", 0, RUN_1))
        self.assertIsNone(parse("x_Q01f00d0.tif"))
        self.assertIsNone(parse("plate.tif"))

    def test_prefix_time(self):
        self.assertEqual(prefix_time("localhost241119080002"), dt.datetime(2024, 11, 19, 8, 0))
        self.assertIsNone(prefix_time("plate"))
        self.assertIsNone(prefix_time("localhost241399080002"))

    def test_image_time_signed_low_word(self):
        import tifffile
        with tempfile.TemporaryDirectory() as tmp:
            for when in (dt.datetime(2024, 11, 19, 8, 14, 27), dt.datetime(2024, 11, 19, 8, 3, 1)):
                path = Path(tmp) / "a.tif"
                tifffile.imwrite(path, np.zeros((8, 8), np.uint16), extratags=cellomics_tags(when))
                self.assertEqual(image_time(str(path)), when)
            tifffile.imwrite(Path(tmp) / "b.tif", np.zeros((8, 8), np.uint16))
            self.assertIsNone(image_time(str(Path(tmp) / "b.tif")))

    def test_scan_keeps_runs_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_plate(Path(tmp))
            inv = scan(tmp)
            self.assertEqual(inv.tiff_count, 17)
            self.assertEqual(inv.unmatched, 1)
            summary = inv.summary(0)
            self.assertEqual(summary["images"], 8)
            self.assertEqual([c["channel"] for c in summary["channels"]], [0, 1])
            self.assertEqual(summary["plate"], 96)
            self.assertEqual(summary["fields_max"], 2)
            acqs = summary["acquisitions"]
            self.assertEqual([a["prefix"] for a in acqs], [RUN_1, RUN_2])
            self.assertEqual([a["source"] for a in acqs], ["name", "name"])

    def test_scan_several_folders_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "a" / "b"
            b.mkdir(parents=True)
            write_plate(b, runs=((RUN_1, None),))
            inv = scan([str(a), str(b), str(Path(tmp) / "missing")])
            self.assertEqual(len(inv.channel(0)), 4)
            self.assertEqual(inv.duplicates, 9)
            self.assertEqual(len(inv.missing), 1)

    def test_plate_name_time_for_first_t_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_plate(Path(tmp), runs=((RUN_2, None),), times=(1, 2), fields=1)
            acqs = scan(tmp).acquisitions(0)
            self.assertEqual([(a["t"], a["source"]) for a in acqs], [(1, "name"), (2, "")])
            self.assertEqual(resolve(acqs, {})["missing"], 1)
            when = dt.datetime(2024, 11, 20, 9, 0)
        with tempfile.TemporaryDirectory() as tmp:
            write_plate(Path(tmp), runs=((RUN_2, when),), times=(1, 2), fields=1)
            hours = [r["hours"] for r in resolve(scan(tmp).acquisitions(0), {})["rows"]]
            self.assertEqual(hours, [0.0, 1.0])


class Timing(unittest.TestCase):
    def acqs(self):
        return [
            {"id": "r1", "prefix": "p1", "t": 0, "detected": "2024-11-19T08:10:00"},
            {"id": "r2", "prefix": "p2", "t": 0, "detected": "2024-11-20T08:40:00"},
            {"id": "r3", "prefix": "p3", "t": 0, "detected": ""},
        ]

    def test_hours_from_first_acquisition(self):
        table = resolve(self.acqs(), {})
        hours = {r["id"]: r["hours"] for r in table["rows"]}
        self.assertEqual(hours, {"r1": 0.0, "r2": 24.5, "r3": None})
        self.assertEqual(table["missing"], 1)

    def test_zero_manual_exclude(self):
        timing = {"zero": "2024-11-19T06:10:00", "rows": {"r3": {"hours": 48}, "r2": {"include": False}}}
        table = resolve(self.acqs(), timing)
        rows = {r["id"]: r for r in table["rows"]}
        self.assertEqual(rows["r1"]["hours"], 2.0)
        self.assertEqual(rows["r3"]["hours"], 48.0)
        self.assertFalse(rows["r2"]["include"])
        self.assertEqual((table["included"], table["missing"]), (2, 0))

    def test_single_acquisition_needs_no_time(self):
        table = resolve(self.acqs()[2:], {})
        self.assertEqual(table["rows"][0]["hours"], 0.0)
        self.assertEqual(table["missing"], 0)

    def test_labels_repeat(self):
        rows = [{"id": "a", "include": True, "hours": 0.0, "prefix": "p1", "t": 0},
                {"id": "b", "include": True, "hours": 0.0, "prefix": "p2", "t": 0},
                {"id": "c", "include": True, "hours": 24.0, "prefix": "p2", "t": 1}]
        self.assertEqual(labels(rows), {"a": "0 h, p1 t0", "b": "0 h, p2 t0", "c": "24 h"})


class Settings(unittest.TestCase):
    def test_folders_not_stored(self):
        from counter import settings

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LOCALAPPDATA": tmp}):
            # File from an earlier version, with folders in it
            settings._file().write_text(json.dumps({"input_dirs": ["D:/old"], "output_dir": "D:/out",
                                                    "threshold": 0.6}), encoding="utf-8")
            loaded = settings.load()
            self.assertEqual((loaded["input_dirs"], loaded["output_dir"], loaded["threshold"]), ([], "", 0.6))
            settings.save({"input_dirs": ["D:/new"], "output_dir": "D:/out2", "timing": {"rows": {}},
                           "min_distance": 7})
            stored = json.loads(settings._file().read_text(encoding="utf-8"))
            self.assertNotIn("input_dirs", stored)
            self.assertNotIn("output_dir", stored)
            self.assertNotIn("timing", stored)
            self.assertEqual((stored["threshold"], stored["min_distance"]), (0.6, 7))


class Detection(unittest.TestCase):
    def test_filtered_candidates_equal_direct_detection(self):
        for seed in range(6):
            probs = blobs((300, 280), n=120, seed=seed)
            for md in (2, 5, 9):
                coords, values = candidates(probs, md)
                for threshold in (FLOOR, 0.1, 0.23, 0.5, 0.77):
                    direct = detect(probs, threshold, md)
                    filtered = coords[values > threshold]
                    self.assertEqual(sorted(map(tuple, direct)), sorted(map(tuple, filtered)),
                                     f"seed {seed} md {md} threshold {threshold}")


@unittest.skipIf(MODEL is None, "no .pth model in the repository root")
class EngineCpu(unittest.TestCase):
    def test_torch_cpu_matches_cli_preprocessing(self):
        from counter.engine import TorchEngine
        from inference import TorchBackend

        raw = blobs((256, 264), n=25, seed=3)
        engine = TorchEngine(str(MODEL), "cpu")
        probs, _z = engine.infer([raw, raw])
        self.assertEqual(probs.shape, (2, 256, 264))
        reference = TorchBackend(str(MODEL))
        ref_probs, _ = reference.process_batch([raw])
        np.testing.assert_allclose(probs[0], ref_probs[0], atol=1e-5)
        with self.assertRaises(ValueError):
            engine.infer([blobs((150, 300))])

    def test_list_models(self):
        names = [m["name"] for m in list_models()]
        self.assertIn(MODEL.stem, names)

    def test_preview_counts_equal_analysis_counts(self):
        from counter.engine import TorchEngine, load_image
        from counter.preview import Preview, choose_fields

        with tempfile.TemporaryDirectory() as tmp:
            write_plate(Path(tmp))
            inv = scan(tmp)
            images = inv.channel(0)
            run_2 = inv.summary(0)["acquisitions"][1]["id"]
            fields = choose_fields(images, ["C04"], 2, [run_2])
            self.assertEqual([(f.well, f.prefix) for f in fields], [("C04", RUN_2)] * 2)
            run_1 = inv.summary(0)["acquisitions"][0]["id"]
            both = choose_fields(images, ["C04", "B02"], 1, [run_2, run_1])
            self.assertEqual([(f.well, f.prefix) for f in both],
                             [("B02", RUN_2), ("B02", RUN_1), ("C04", RUN_2), ("C04", RUN_1)])
            engine = TorchEngine(str(MODEL), "cpu")
            preview = Preview()

            def progress(done, total, **info):
                pass
            progress.stop = threading.Event()
            self.assertFalse(preview.run(fields, engine, {}, {}, progress)["stopped"])
            shown = preview.detect(0.5, 5, 0)
            self.assertEqual([(w["well"], w["acquisition"], w["fields"]) for w in shown["wells"]],
                             [("C04", run_2, 2)])
            for threshold, md in ((0.3, 5), (0.6, 3)):
                shown = preview.detect(threshold, md, 0)
                for row, field in zip(shown["fields"], fields):
                    probs, _ = engine.infer([load_image(field.path)])
                    self.assertEqual(row["count"], len(detect(probs[0], threshold, md)))
            self.assertTrue(preview.image(0, "brightfield")["src"].startswith("data:image/png"))
            self.assertTrue(preview.image(0, "probability")["src"].startswith("data:image/png"))


@unittest.skipIf(MODEL is None, "no .pth model in the repository root")
@unittest.skipIf(not EXCEL, "openpyxl not installed")
class AnalysisCpu(unittest.TestCase):
    def run_plate(self, out: Path, data: Path, qc_per_well=1, stop_after=None):
        from counter.analysis import Options, run
        from counter.engine import TorchEngine

        inv = scan(str(data))
        table = resolve(inv.acquisitions(0), {})
        engine = TorchEngine(str(MODEL), "cpu")

        def progress(done, total, **info):
            progress.seen.append((done, total))
            if stop_after is not None and done >= stop_after:
                progress.stop.set()
        progress.seen = []
        progress.stop = threading.Event()
        opts = Options(0.5, 5, 0, qc_per_well=qc_per_well, loader_threads=2,
                       acquisitions={r["id"]: r for r in table["rows"]})
        result = run(inv.channel(0), engine, opts, str(out), {"B02": "Drug 1uM", "C04": "Vehicle"}, progress)
        return result, progress.seen

    def test_two_runs_stay_apart_in_tables_and_plots(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            data.mkdir()
            write_plate(data)
            result, seen = self.run_plate(out, data)
            self.assertFalse(result["stopped"])
            self.assertEqual(result["counted"], 8)
            self.assertEqual(seen[-1], (8, 8))
            self.assertEqual([a["label"] for a in result["acquisitions"]], ["0 h", "25 h"])
            for name in ("cell_counts.xlsx", "run_settings.json", "cell_count_over_time.png",
                         "cell_count_over_time_normalized.png", "cell_count_per_well_faceted.png",
                         "cell_count_per_well_faceted_normalized.png"):
                self.assertTrue((out / name).exists(), name)
            self.assertFalse((out / "per_well_counts_all_subfolders.xlsx").exists())
            self.assertEqual(len(list((out / "QC").glob("*_overlay.png"))), 2)
            sheets = pd.read_excel(out / "cell_counts.xlsx", sheet_name=None)
            self.assertEqual(list(sheets), ["Per well", "Per field", "Wide"])
            per_well = sheets["Per well"]
            self.assertEqual(len(per_well), 4)
            self.assertEqual(sorted(per_well["Time (h)"].unique()), [0.0, 25.0])
            self.assertEqual(set(per_well["Fields"]), {2})
            self.assertEqual(len(sheets["Per field"]), 8)
            self.assertEqual(list(sheets["Wide"].columns), ["Well", "Treatment", "0 h", "25 h"])
            self.assertEqual(per_well["Cells"].sum(), sheets["Per field"]["Cells"].sum())
            record = json.loads((out / "run_settings.json").read_text(encoding="utf-8"))
            self.assertEqual(record["brightfield_channel"], 0)
            self.assertEqual(len(record["acquisitions"]), 2)

    def test_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            data.mkdir()
            write_plate(data)
            result, _ = self.run_plate(out, data, qc_per_well=0, stop_after=1)
            self.assertTrue(result["stopped"])
            self.assertFalse((out / "cell_counts.xlsx").exists())


if __name__ == "__main__":
    unittest.main()
