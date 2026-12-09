"""Runtime setup for Cell Counter, all files in runtime/ inside the repository

python tools/bootstrap.py           Python packages with CUDA PyTorch, Node, interface build, fonts
python tools/bootstrap.py --ui      Node, interface build and fonts only
python tools/bootstrap.py --demo    also the demo interface in frontend/dist-demo
python tools/bootstrap.py --ui --if-stale   build the interface only when its source files changed

Needs a network connection. The system Python, CUDA and other programs do not change
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"
VENV = RUNTIME / "venv"
NODE_DIR = RUNTIME / "node"
FRONTEND = ROOT / "frontend"
FONTS = ROOT / "counter" / "assets" / "fonts"

NODE_VERSION = "v24.22.1"
NODE_DIST = f"https://nodejs.org/dist/{NODE_VERSION}"
NODE_ZIP = f"node-{NODE_VERSION}-win-x64.zip"

# CUDA 12.8 build: own CUDA and cuDNN DLLs, no system CUDA toolkit needed
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
TORCH_PACKAGES = ["torch", "torchvision"]

SORA = {"Sora-Regular.ttf": "sora-latin-400-normal.woff", "Sora-SemiBold.ttf": "sora-latin-600-normal.woff"}


def step(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(cmd: list, **kw) -> None:
    print("  " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def python_packages() -> None:
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or later needed.")
    py = venv_python()
    if not py.exists():
        step("Python environment")
        run([sys.executable, "-m", "venv", VENV])
    run([py, "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check", "-q"])

    step("PyTorch, CUDA build")
    probe = subprocess.run([py, "-c", "import torch; print(torch.version.cuda or '')"],
                           capture_output=True, text=True)
    if probe.returncode == 0 and probe.stdout.strip():
        print(f"  installed, CUDA {probe.stdout.strip()}")
    else:
        run([py, "-m", "pip", "install", "--upgrade", "--force-reinstall", *TORCH_PACKAGES,
             "--index-url", TORCH_INDEX, "--disable-pip-version-check"])

    step("Other Python packages")
    run([py, "-m", "pip", "install", "-r", ROOT / "requirements.txt", "--disable-pip-version-check"])


def download(url: str, target: Path) -> None:
    print(f"  {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response, open(target, "wb") as fh:
        shutil.copyfileobj(response, fh)


def node() -> Path:
    exe = NODE_DIR / "node.exe"
    if exe.exists():
        return NODE_DIR
    if os.name != "nt":
        found = shutil.which("node")
        if not found:
            sys.exit("Node not found. Install Node 24 and start again.")
        return Path(found).parent
    step(f"Node {NODE_VERSION}, portable")
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        tmp = Path(tmp)
        archive = tmp / NODE_ZIP
        sums = tmp / "SHASUMS256.txt"
        download(f"{NODE_DIST}/{NODE_ZIP}", archive)
        download(f"{NODE_DIST}/SHASUMS256.txt", sums)
        expected = next((line.split()[0] for line in sums.read_text().splitlines()
                         if line.strip().endswith(NODE_ZIP)), "")
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if not expected or expected != actual:
            sys.exit("Node download checksum does not match. Nothing installed.")
        out = tmp / "out"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out)
        inner = next(out.iterdir())
        shutil.move(str(inner), str(NODE_DIR))
    return NODE_DIR


def stale() -> bool:
    """Interface source newer than the build, for example after git pull"""
    built = FRONTEND / "dist" / "index.html"
    if not built.exists() or not all((FONTS / name).exists() for name in SORA):
        return True
    names = ("index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json")
    sources = [FRONTEND / n for n in names] + list((FRONTEND / "src").rglob("*"))
    limit = built.stat().st_mtime
    return any(p.is_file() and p.stat().st_mtime > limit for p in sources)


def interface(node_dir: Path, demo: bool) -> None:
    step("Interface")
    env = dict(os.environ, PATH=str(node_dir) + os.pathsep + os.environ.get("PATH", ""))
    cli = node_dir / "node_modules" / "npm" / "bin" / "npm-cli.js"
    if cli.exists():
        npm = [node_dir / ("node.exe" if os.name == "nt" else "node"), cli]
    else:
        npm = [shutil.which("npm", path=env["PATH"]) or "npm"]
    lock = FRONTEND / "package-lock.json"
    installed = FRONTEND / "node_modules" / ".package-lock.json"
    if not installed.exists() or (lock.exists() and lock.stat().st_mtime > installed.stat().st_mtime):
        run([*npm, "ci" if lock.exists() else "install", "--no-audit", "--no-fund"], cwd=FRONTEND, env=env)
    run([*npm, "run", "build"], cwd=FRONTEND, env=env)
    if demo:
        run([*npm, "run", "build:demo"], cwd=FRONTEND, env=env)


def fonts() -> None:
    """Sora TTF files for the QC images, from the bundled web fonts"""
    step("Fonts for QC images")
    source = FRONTEND / "node_modules" / "@fontsource" / "sora"
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        py = venv_python()
        if py.exists() and Path(sys.executable).resolve() != py.resolve():
            run([py, __file__, "--fonts-only"])
            return
        print("  fontTools not installed. QC images use DejaVu Sans")
        return
    FONTS.mkdir(parents=True, exist_ok=True)
    for name, woff in SORA.items():
        font = TTFont(source / "files" / woff)
        font.flavor = None
        font.save(FONTS / name)
        print(f"  {name}")
    licence = source / "LICENSE"
    if licence.exists():
        shutil.copyfile(licence, FONTS / "OFL.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cell Counter runtime setup")
    parser.add_argument("--ui", action="store_true", help="Node, interface build and fonts only")
    parser.add_argument("--demo", action="store_true", help="also build the demo interface")
    parser.add_argument("--if-stale", action="store_true", help="with --ui: only when the interface source changed")
    parser.add_argument("--fonts-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    RUNTIME.mkdir(exist_ok=True)
    if args.fonts_only:
        fonts()
        return
    if args.ui and args.if_stale and not stale():
        return
    if not args.ui:
        python_packages()
    interface(node(), args.demo)
    fonts()
    print("\nSetup complete.")


if __name__ == "__main__":
    main()
