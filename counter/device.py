"""GPU check at launch"""

from __future__ import annotations

import os
import threading
import time


def check() -> dict:
    info = {
        "state": "done",
        "gpu": False,
        "name": "",
        "memory_gb": 0.0,
        "cuda": "",
        "torch": "",
        "torch_cuda_build": False,
        "onnx_providers": [],
        "cpu": os.cpu_count() or 1,
        "reason": "",
        "seconds": 0.0,
    }
    started = time.time()
    # torch first, so onnxruntime finds the CUDA libraries that torch ships
    try:
        import torch
    except Exception as exc:
        info["reason"] = f"PyTorch not available: {exc}"
        info["seconds"] = round(time.time() - started, 1)
        return info
    try:
        import onnxruntime as ort
        info["onnx_providers"] = list(ort.get_available_providers())
    except Exception:
        pass

    info["torch"] = torch.__version__
    info["cuda"] = torch.version.cuda or ""
    info["torch_cuda_build"] = torch.version.cuda is not None
    if not info["torch_cuda_build"]:
        info["reason"] = "PyTorch CPU build installed. GPU use needs the CUDA build."
    elif not torch.cuda.is_available():
        info["reason"] = "No CUDA device found. Check the NVIDIA driver."
    else:
        try:
            props = torch.cuda.get_device_properties(0)
            probe = torch.ones(256, device="cuda")
            if float((probe * 2).sum().item()) != 512.0:
                raise RuntimeError("test calculation gave an incorrect result")
            info["gpu"] = True
            info["name"] = props.name
            info["memory_gb"] = round(props.total_memory / 1024 ** 3, 1)
        except Exception as exc:
            info["reason"] = f"GPU test failed: {exc}"
    from .isolation import loaded_libraries, removed
    info["libraries"] = loaded_libraries()
    info["foreign"] = [lib["path"] for lib in info["libraries"] if not lib["inside"]]
    info["isolated_path"] = list(removed["path"])
    info["isolated_vars"] = list(removed["vars"])
    info["seconds"] = round(time.time() - started, 1)
    return info


class DeviceCheck:
    """Runs check() in the background so the window opens at once"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._result: dict = {"state": "running"}
        self.start()

    def start(self) -> None:
        with self._lock:
            self._result = {"state": "running"}

        def run() -> None:
            result = check()
            with self._lock:
                self._result = result

        threading.Thread(target=run, daemon=True).start()

    def status(self) -> dict:
        with self._lock:
            return dict(self._result)

    def wait(self, timeout: float = 120.0) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            current = self.status()
            if current.get("state") != "running":
                return current
            time.sleep(0.1)
        return self.status()
