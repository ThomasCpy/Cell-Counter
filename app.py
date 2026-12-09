"""Cell Counter desktop app

python app.py          window with frontend/dist/index.html
python app.py --dev    window with the Vite dev server (npm run dev in frontend/)
"""

from __future__ import annotations

import multiprocessing
import os
import re
import sys

from counter.isolation import isolate

isolate()  # before any import of torch or onnxruntime

import webview  # noqa: E402

from counter import __version__, settings  # noqa: E402
from counter.analysis import Options, run as run_analysis  # noqa: E402
from counter.device import DeviceCheck  # noqa: E402
from counter.engine import Engines, list_models  # noqa: E402
from counter.files import Inventory, scan  # noqa: E402
from counter.jobs import Jobs  # noqa: E402
from counter.paths import bundled, default_output_root, frozen  # noqa: E402
from counter.preview import MAX_FIELDS, Preview, choose_fields  # noqa: E402
from counter.timing import resolve  # noqa: E402

UI_FILE = bundled("frontend", "dist", "index.html")
DEV_URL = "http://localhost:5173"
RESULT_FILES = ("cell_counts.xlsx", "run_settings.json")


class Api:
    """Methods called from the interface as window.pywebview.api.<name>"""

    def __init__(self) -> None:
        self._device = DeviceCheck()
        self._jobs = Jobs()
        self._engines = Engines()
        self._preview = Preview()
        self._inventory: Inventory | None = None
        self._treatments: dict[str, str] = {}
        self._tecan_path = ""
        self._last_result: dict | None = None

    # State and settings

    def app_status(self) -> dict:
        return {"version": __version__, "frozen": frozen(), "device": self._device.status(),
                "settings": settings.load(), "result": self._last_result,
                "running": self._jobs.running("analysis")}

    def device_status(self) -> dict:
        return self._device.status()

    def device_check(self) -> dict:
        if self._jobs.running():
            return {"error": "Device check not possible while a job runs."}
        self._device.start()
        return self._device.status()

    def settings_save(self, partial: dict) -> dict:
        return settings.save(partial)

    # Files

    def choose_folder(self, start: str = "") -> dict:
        if not webview.windows:
            return {"path": ""}
        chosen = webview.windows[0].create_file_dialog(
            webview.FileDialog.FOLDER, directory=start if start and os.path.isdir(start) else "")
        return {"path": (chosen[0] if isinstance(chosen, (list, tuple)) else chosen) or ""}

    def choose_file(self, kind: str, start: str = "") -> dict:
        types = {
            "tecan": ("Tecan D300e protocol (*.tdd;*.dtt;*.xml)", "All files (*.*)"),
            "model": ("Model (*.pth;*.onnx)",),
        }.get(kind, ("All files (*.*)",))
        if not webview.windows:
            return {"path": ""}
        folder = start if start and os.path.isdir(start) else (os.path.dirname(start) if start else "")
        chosen = webview.windows[0].create_file_dialog(webview.FileDialog.OPEN, directory=folder,
                                                       file_types=types)
        return {"path": (chosen[0] if isinstance(chosen, (list, tuple)) else chosen) or ""}

    def folder_check(self, path: str) -> dict:
        path = (path or "").strip().strip('"')
        if re.match(r"^[a-z]+://", path, re.IGNORECASE):
            return {"error": "Web links not supported. Use a local or network folder path."}
        if not path or not os.path.isdir(path):
            return {"error": "Folder not found."}
        return {"path": os.path.normpath(path)}

    def scan_input(self, folders: list, channel: int) -> dict:
        folders = [os.path.normpath(f) for f in (folders or []) if f]
        if not folders:
            self._inventory = None
            self._preview.clear()
            return {"error": "No image folder."}
        self._inventory = scan(folders)
        self._preview.clear()
        out = self._inventory.summary(int(channel))
        name = os.path.basename(folders[0])
        if len(folders) > 1:
            name += f" and {len(folders) - 1} more"
        out["suggested_output"] = str(default_output_root() / name)
        return out

    def input_summary(self, channel: int) -> dict:
        if self._inventory is None:
            return {"error": "No image folder."}
        return self._inventory.summary(int(channel))

    def time_table(self, channel: int, timing: dict) -> dict:
        if self._inventory is None:
            return {"error": "No image folder."}
        return resolve(self._inventory.acquisitions(int(channel)), timing)

    def output_check(self, folder: str) -> dict:
        if not folder:
            return {"exists": False, "results": False}
        exists = os.path.isdir(folder)
        results = exists and any(os.path.exists(os.path.join(folder, n)) for n in RESULT_FILES)
        return {"exists": exists, "results": results}

    def tecan_read(self, path: str) -> dict:
        if not path:
            self._treatments, self._tecan_path = {}, ""
            return {"wells": 0, "treatments": []}
        if not os.path.isfile(path):
            return {"error": "File not found."}
        try:
            from inference import parse_tecan_d300e_xml
            treatments = parse_tecan_d300e_xml(path)
        except Exception as exc:
            return {"error": f"Tecan file not read: {exc}"}
        self._treatments, self._tecan_path = treatments, path
        return {"wells": len(treatments), "treatments": sorted(set(treatments.values())),
                "map": treatments}

    def models(self, extra: str = "") -> dict:
        wanted = [p for p in (extra, settings.load().get("model_path", "")) if p]
        return {"models": list_models(wanted)}

    def open_path(self, path: str) -> dict:
        if not path or not os.path.exists(path):
            return {"error": "Path not found."}
        if os.name == "nt":
            os.startfile(path)  # noqa: S606
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
        return {"ok": True}

    # Preview

    def preview_start(self, opts: dict) -> dict:
        if self._inventory is None:
            return {"error": "No image folder."}
        if self._jobs.running():
            return {"error": "A job runs. Wait until it stops."}
        wells = [str(w).upper() for w in opts.get("wells") or []]
        if not wells:
            return {"error": "No test well selected."}
        model = opts.get("model_path") or ""
        if not os.path.isfile(model):
            return {"error": "Model file not found."}
        acquisitions = [str(a) for a in opts.get("acquisitions") or []]
        images = self._inventory.channel(int(opts.get("channel", 0)))
        fields = choose_fields(images, wells, int(opts.get("per_well", 3)), acquisitions)
        if not fields:
            return {"error": "No brightfield image in the test wells."}
        if len(fields) > MAX_FIELDS:
            return {"error": f"Too many preview fields: {len(fields)}. Maximum {MAX_FIELDS}. "
                             "Select fewer wells, time points or fields per well."}
        device = opts.get("device", "gpu")
        key = {"model_path": model, "device": device, "channel": int(opts.get("channel", 0)),
               "wells": wells, "per_well": int(opts.get("per_well", 3)), "acquisitions": acquisitions}

        def work(progress):
            progress(0, len(fields), step="Loading model")
            engine = self._engines.get(model, device, int(opts.get("batch_size") or 0))
            return self._preview.run(fields, engine, self._treatments, key, progress)

        return {"job": self._jobs.start("preview", work)}

    def preview_detect(self, threshold: float, min_distance: int, index: int = 0) -> dict:
        return self._preview.detect(threshold, min_distance, int(index))

    def preview_image(self, index: int, layer: str = "brightfield") -> dict:
        return self._preview.image(int(index), layer)

    # Analysis

    def analysis_start(self, opts: dict) -> dict:
        if self._inventory is None:
            return {"error": "No image folder."}
        if self._jobs.running():
            return {"error": "A job runs. Wait until it stops."}
        model = opts.get("model_path") or ""
        if not os.path.isfile(model):
            return {"error": "Model file not found."}
        output_dir = opts.get("output_dir") or ""
        if not output_dir:
            return {"error": "No output folder."}
        channel = int(opts.get("channel", 0))
        images = self._inventory.channel(channel)
        if not images:
            return {"error": f"No brightfield image in channel d{channel}."}
        table = resolve(self._inventory.acquisitions(channel), opts.get("timing") or {})
        if table["included"] == 0:
            return {"error": "No acquisition included. Check Time points."}
        if table["missing"]:
            return {"error": f"Time (h) not set for {table['missing']} acquisitions. Set it in Time points."}
        device = opts.get("device", "gpu")
        options = Options(threshold=float(opts.get("threshold", 0.5)),
                          min_distance=int(opts.get("min_distance", 5)), channel=channel,
                          qc_per_well=int(opts.get("qc_per_well", 10)),
                          loader_threads=int(opts.get("loader_threads") or 0),
                          acquisitions={r["id"]: r for r in table["rows"]})
        meta = {"input_folders": self._inventory.roots, "model": model, "device": device,
                "tecan_file": self._tecan_path, "time_zero": table["zero"], "app_version": __version__}

        def work(progress):
            progress(0, len(images), step="Loading model")
            engine = self._engines.get(model, device, int(opts.get("batch_size") or 0))
            result = run_analysis(images, engine, options, output_dir, self._treatments, progress, meta)
            if not result.get("stopped"):
                self._last_result = result
            return result

        return {"job": self._jobs.start("analysis", work)}

    def job_status(self, job: str) -> dict:
        return self._jobs.status(job)

    def job_stop(self, job: str) -> dict:
        return self._jobs.stop(job)


def main() -> None:
    multiprocessing.freeze_support()
    dev = "--dev" in sys.argv
    if dev:
        url = DEV_URL
    else:
        if not UI_FILE.exists():
            sys.exit("Interface not built. Run run.cmd, or npm install and npm run build in frontend/.")
        url = UI_FILE.as_uri()
    dark = settings.load().get("theme") == "dark"
    webview.create_window(
        title="Cell Counter",
        url=url,
        js_api=Api(),
        width=1400,
        height=880,
        min_size=(1120, 720),
        background_color="#0A121C" if dark else "#F5FAFF",
        text_select=False,
    )
    webview.start(debug=dev and not frozen(), private_mode=True)


if __name__ == "__main__":
    main()
