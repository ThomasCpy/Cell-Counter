"""Model loading, batched inference and peak detection"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
from skimage.feature import peak_local_max

from .paths import model_dirs

# Lowest threshold the preview supports; candidates above it are cached
FLOOR = 0.05
MAX_BATCH = 64
GPU_MEMORY_SHARE = 0.85
# Reflect pad of the sigma 50 background blur in inference.TorchBackend
MIN_SIDE = 200


def list_models(extra: list[str] | None = None) -> list[dict]:
    """Models in models/ and the app folder, grouped by name"""
    found: dict[str, dict] = {}
    candidates: list[Path] = []
    for folder in model_dirs():
        if folder.is_dir():
            candidates += sorted(folder.glob("*.pth")) + sorted(folder.glob("*.onnx"))
    candidates += [Path(p) for p in (extra or []) if p and Path(p).is_file()]
    for path in candidates:
        key = str(path.with_suffix("")).lower()
        entry = found.setdefault(key, {"name": path.stem, "folder": str(path.parent),
                                       "formats": [], "paths": {}})
        fmt = path.suffix.lower().lstrip(".")
        if fmt not in entry["formats"]:
            entry["formats"].append(fmt)
            entry["paths"][fmt] = str(path)
    out = []
    for entry in found.values():
        entry["path"] = entry["paths"].get("pth") or entry["paths"].get("onnx")
        entry["size_mb"] = round(Path(entry["path"]).stat().st_size / 1024 ** 2, 1)
        out.append(entry)
    return sorted(out, key=lambda e: e["name"].lower())


def load_image(path: str) -> np.ndarray | None:
    from dataset import load_as_float
    img = load_as_float(path)
    return None if img is None else np.ascontiguousarray(img, dtype=np.float32)


def detect(probs: np.ndarray, threshold: float, min_distance: int) -> np.ndarray:
    """Same call as the CLI: local maxima of the probability map"""
    return peak_local_max(probs, min_distance=int(min_distance), threshold_abs=float(threshold))


def candidates(probs: np.ndarray, min_distance: int) -> tuple[np.ndarray, np.ndarray]:
    """Peaks at FLOOR with their values; peaks at a higher threshold are the subset above it"""
    coords = detect(probs, FLOOR, min_distance)
    return coords, probs[coords[:, 0], coords[:, 1]] if len(coords) else np.zeros(0, np.float32)


def _torch_backend(pth_path: str, device: str):
    """inference.TorchBackend with an explicit device instead of auto"""
    import torch
    import torch.nn.functional as F
    from inference import TorchBackend
    from model import UNet

    class DeviceBackend(TorchBackend):
        def __init__(self) -> None:
            self.torch = torch
            self.F = F
            self.device = torch.device("cuda" if device == "gpu" else "cpu")
            self.is_gpu = self.device.type == "cuda"
            self._gauss_kernels = {}
            torch.backends.cudnn.benchmark = True
            if not self.is_gpu:
                torch.set_num_threads(os.cpu_count() or 1)
            model = UNet(n_channels=1, n_classes=1)
            model.load_state_dict(torch.load(pth_path, map_location=self.device))
            self.model = model.eval().to(self.device)

    return DeviceBackend()


class TorchEngine:
    """PyTorch UNet on cuda or cpu, batch size from measured memory"""

    def __init__(self, pth_path: str, device: str, batch_size: int = 0) -> None:
        import torch

        backend = _torch_backend(pth_path, device)
        self.backend = backend
        self.torch = torch
        self.path = pth_path
        self.device = "gpu" if backend.is_gpu else "cpu"
        self.fixed_batch = int(batch_size or 0)
        self._batch: dict[tuple, int] = {}
        self.name = (f"PyTorch, {torch.cuda.get_device_name(0)}" if backend.is_gpu
                     else f"PyTorch, CPU ({torch.get_num_threads()} threads)")

    def batch_for(self, shape: tuple) -> int:
        if self.fixed_batch:
            return self.fixed_batch
        if self.device == "cpu":
            return 1
        return self._batch.get(shape, 1)

    def _tune(self, raw: np.ndarray) -> None:
        """Run one image, measure peak memory, set the batch for this shape"""
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        self.backend.process_batch([raw])
        torch.cuda.synchronize()
        peak = max(1, torch.cuda.max_memory_allocated() - base)
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info()
        batch = int(free * GPU_MEMORY_SHARE // peak)
        self._batch[raw.shape] = max(1, min(MAX_BATCH, batch))

    def infer(self, raws: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Equal-shape images in, (probs, zscored) out"""
        torch = self.torch
        raws = [np.asarray(r, dtype=np.float32) for r in raws]
        shape = raws[0].shape
        if min(shape) < MIN_SIDE:
            raise ValueError(f"Image {shape[1]} x {shape[0]} px. The PyTorch path needs "
                             f"{MIN_SIDE} px or more on each side.")
        if self.device == "gpu" and not self.fixed_batch and shape not in self._batch:
            self._tune(raws[0])
        probs, zscored = [], []
        i = 0
        while i < len(raws):
            size = self.batch_for(shape)
            chunk = raws[i:i + size]
            try:
                p, z = self.backend.process_batch(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                if self.fixed_batch:
                    self.fixed_batch = max(1, size // 2)
                else:
                    self._batch[shape] = max(1, size // 2)
                continue
            probs.append(p)
            zscored.append(z)
            i += len(chunk)
        return np.concatenate(probs), np.concatenate(zscored)


class OnnxEngine:
    """onnxruntime model, CUDA provider for gpu, CPU provider for cpu"""

    def __init__(self, onnx_path: str, device: str, batch_size: int = 0) -> None:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if device == "gpu":
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError("onnxruntime has no CUDA provider. Use the .pth model or CPU.")
            providers = ["CUDAExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        options = ort.SessionOptions()
        if device != "gpu":
            options.intra_op_num_threads = os.cpu_count() or 1
        self.session = ort.InferenceSession(onnx_path, sess_options=options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.path = onnx_path
        self.device = device
        self.fixed_batch = int(batch_size or 0)
        self.name = f"onnxruntime, {'CUDA' if device == 'gpu' else 'CPU'}"

    def batch_for(self, shape: tuple) -> int:
        return self.fixed_batch or 1

    def infer(self, raws: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        import scipy.ndimage as ndi
        from inference import pad_to_multiple

        probs, zscored = [], []
        for raw in raws:
            raw = np.asarray(raw, dtype=np.float32)
            img = raw - ndi.gaussian_filter(raw, sigma=50.0)
            img = (img - np.mean(img)) / max(np.std(img), 1e-2)
            padded, h, w = pad_to_multiple(img, multiple=8)
            tensor = np.expand_dims(padded, axis=(0, 1)).astype(np.float32)
            logits = self.session.run(None, {self.input_name: tensor})[0][0, 0][:h, :w]
            probs.append(1.0 / (1.0 + np.exp(-logits)))
            zscored.append(img.astype(np.float32))
        return np.stack(probs).astype(np.float32), np.stack(zscored)


def build(path: str, device: str, batch_size: int = 0):
    if path.lower().endswith(".onnx"):
        return OnnxEngine(path, device, batch_size)
    return TorchEngine(path, device, batch_size)


class Engines:
    """Keeps one loaded model; loads again when model, device or batch changes"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine = None
        self._key: tuple | None = None

    def get(self, path: str, device: str, batch_size: int = 0):
        key = (os.path.normcase(os.path.abspath(path)), device, int(batch_size or 0))
        with self._lock:
            if self._engine is None or self._key != key:
                self._engine = None
                self._release()
                self._engine = build(path, device, batch_size)
                self._key = key
            return self._engine

    @staticmethod
    def _release() -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
