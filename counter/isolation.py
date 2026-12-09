"""Keep system CUDA, cuDNN, TensorRT and onnxruntime installs out of this process

Process-local only: the system PATH and variables stay unchanged
"""

from __future__ import annotations

import glob
import os
import sys

FOREIGN_DLLS = ("cudart64_*.dll", "cudnn*.dll", "cublas64_*.dll", "cublasLt64_*.dll",
                "nvinfer*.dll", "onnxruntime*.dll")
FOREIGN_VARS = ("CUDA_PATH", "CUDA_HOME", "CUDNN", "TENSORRT", "TRT_LIB")
WATCHED = ("cudart", "cudnn", "cublas", "cufft", "curand", "cusolver", "cusparse",
           "nvrtc", "nvjitlink", "nvinfer", "onnxruntime")

removed: dict[str, list[str]] = {"path": [], "vars": []}


def _holds_foreign_dll(folder: str) -> bool:
    return any(glob.glob(os.path.join(folder, pattern)) for pattern in FOREIGN_DLLS)


def isolate() -> dict:
    """Call before the first import of torch or onnxruntime"""
    if os.name != "nt":
        return removed
    own = os.path.normcase(os.path.abspath(sys.prefix))
    keep = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        inside = os.path.normcase(os.path.abspath(entry)).startswith(own)
        if not inside and os.path.isdir(entry) and _holds_foreign_dll(entry):
            removed["path"].append(entry)
            continue
        keep.append(entry)
    os.environ["PATH"] = os.pathsep.join(keep)
    for name in list(os.environ):
        if name.upper().startswith(FOREIGN_VARS):
            removed["vars"].append(name)
            os.environ.pop(name, None)
    return removed


def loaded_libraries() -> list[dict]:
    """CUDA, cuDNN and onnxruntime DLLs loaded in this process, with their origin"""
    if os.name != "nt":
        return []
    import ctypes
    from ctypes import wintypes

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
                                           wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                           wintypes.DWORD]
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE,
                                           wintypes.LPWSTR, wintypes.DWORD]
    process = kernel.GetCurrentProcess()
    count = 2048
    modules = (wintypes.HMODULE * count)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcessModulesEx(process, modules, ctypes.sizeof(modules),
                                      ctypes.byref(needed), 3):
        return []
    own = [os.path.normcase(os.path.abspath(p)) for p in
           {sys.prefix, getattr(sys, "_MEIPASS", sys.prefix), os.path.dirname(sys.executable)}]
    out = []
    buffer = ctypes.create_unicode_buffer(1024)
    for i in range(min(count, needed.value // ctypes.sizeof(wintypes.HMODULE))):
        if not modules[i]:
            continue
        psapi.GetModuleFileNameExW(process, modules[i], buffer, 1024)
        path = buffer.value
        name = os.path.basename(path).lower()
        if not name.startswith(WATCHED):
            continue
        norm = os.path.normcase(os.path.abspath(path))
        out.append({"name": os.path.basename(path), "path": path,
                    "inside": any(norm.startswith(root) for root in own)})
    return sorted(out, key=lambda e: e["name"].lower())
