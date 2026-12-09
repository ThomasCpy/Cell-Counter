"""Desktop app build: dist/Cell Counter/Cell Counter.exe and a desktop shortcut

python tools/build_exe.py                 build, copy models, make the shortcut
python tools/build_exe.py --no-shortcut   build and copy models only

Run with the runtime Python (runtime/venv) after tools/bootstrap.py
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "Cell Counter"
BUILD = ROOT / "build"
DIST = ROOT / "dist"
APP = DIST / NAME
MODEL_PATTERNS = ("*.pth", "*.onnx", "*.onnx.data")
EXCLUDE = ("tensorboard", "pytest", "cellpose", "IPython", "jupyter", "notebook", "tkinter")

# Mark from frontend/src/components/Logo.tsx, viewBox 32
MARK_STAR = ("M11 6C10.3 11 6 15.3 1 16C6 16.7 10.3 21 11 26C11.7 21 14.6 16.9 18 16.55L31 16L18 15.45"
             "C14.6 15.1 11.7 11 11 6Z")
AZURE = (0, 178, 255)


def star_polygon(scale: float) -> list[tuple[float, float]]:
    """Absolute M, C, L, Z path to points; curves as 24 segments"""
    tokens = re.findall(r"[MCLZ]|-?\d*\.?\d+", MARK_STAR)
    points: list[tuple[float, float]] = []
    i, cmd = 0, ""
    while i < len(tokens):
        if tokens[i] in "MCLZ":
            cmd = tokens[i]
            i += 1
            if cmd == "Z":
                continue
        nums = [float(t) for t in tokens[i:i + (6 if cmd == "C" else 2)]]
        i += len(nums)
        if cmd in "ML":
            points.append((nums[0], nums[1]))
        else:
            x0, y0 = points[-1]
            x1, y1, x2, y2, x3, y3 = nums
            for k in range(1, 25):
                t = k / 24
                u = 1 - t
                points.append((u ** 3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3 * x3,
                               u ** 3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3 * y3))
    return [(x * scale, y * scale) for x, y in points]


def make_icon(target: Path) -> Path:
    import numpy as np
    from PIL import Image, ImageDraw

    size = 1024
    scale = size / 32
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(star_polygon(scale), fill=255)
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(xx - 11 * scale, yy - 16 * scale) / (4.2 * scale)
    glow = np.where(r < 1, np.exp(-4.5 * r * r), 0.0)
    base = np.array(AZURE, float)
    rgb = base + (255 - base) * glow[..., None]
    image = Image.fromarray(np.dstack([rgb, np.asarray(mask, float)]).astype(np.uint8), "RGBA")
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, sizes=[(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
    return target


def build(icon: Path) -> None:
    ui = ROOT / "frontend" / "dist" / "index.html"
    if not ui.exists():
        sys.exit("Interface not built. Run tools/bootstrap.py first.")
    sep = os.pathsep
    cmd = [sys.executable, "-m", "PyInstaller", str(ROOT / "app.py"),
           "--name", NAME, "--onedir", "--noconsole", "--noconfirm", "--clean",
           "--icon", str(icon),
           "--distpath", str(DIST), "--workpath", str(BUILD), "--specpath", str(BUILD),
           "--add-data", f"{ROOT / 'frontend' / 'dist'}{sep}frontend/dist",
           "--add-data", f"{ROOT / 'counter' / 'assets'}{sep}counter/assets",
           "--hidden-import", "inference"]
    for module in EXCLUDE:
        cmd += ["--exclude-module", module]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def copy_models() -> list[str]:
    target = APP / "models"
    target.mkdir(exist_ok=True)
    copied = []
    for folder in (ROOT / "models", ROOT):
        for pattern in MODEL_PATTERNS:
            for path in sorted(folder.glob(pattern)):
                shutil.copy2(path, target / path.name)
                copied.append(path.name)
    return copied


def shortcut() -> Path:
    exe = APP / f"{NAME}.exe"
    desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    link = desktop / f"{NAME}.lnk"
    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:CC_LINK); "
        "$s.TargetPath = $env:CC_EXE; $s.WorkingDirectory = $env:CC_DIR; "
        "$s.IconLocation = $env:CC_EXE + ',0'; $s.Save()"
    )
    env = dict(os.environ, CC_LINK=str(link), CC_EXE=str(exe), CC_DIR=str(APP))
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True, env=env)
    return link


def main() -> None:
    parser = argparse.ArgumentParser(description="Cell Counter desktop build")
    parser.add_argument("--no-shortcut", action="store_true", help="no desktop shortcut")
    args = parser.parse_args()
    icon = make_icon(BUILD / "icon.ico")
    build(icon)
    models = copy_models()
    print(f"\nModels: {', '.join(models) if models else 'none found, copy them into ' + str(APP / 'models')}")
    if not args.no_shortcut and os.name == "nt":
        print(f"Shortcut: {shortcut()}")
    print(f"App: {APP / (NAME + '.exe')}")


if __name__ == "__main__":
    main()
