# Cell-Counter
A machine learning based method to count cells from a brightfield input

## Desktop app

The app counts cells in brightfield images on the local computer. It does not use a server or the network during the analysis.

### Requirements

- Windows 10 or 11, 64-bit
- Python 3.10 to 3.13, for the first setup only
- NVIDIA GPU with a current driver. Without a GPU, the app runs on the CPU and is slower.
- Network connection for the first setup only

### Start

1. Put the model files (`.pth`) in the repository folder or in `models/`.
2. Double-click `run.cmd`.

The first start sets up `runtime/`: a Python environment with the CUDA build of PyTorch, a portable Node and the interface build. This takes several minutes. The next starts open the app at once.

### Desktop app

Double-click `build.cmd` after the first start. The result is `dist/Cell Counter/Cell Counter.exe`, with the models in `dist/Cell Counter/models/`. To make a desktop shortcut, right-click the exe, then select Send to, Desktop (create shortcut). Copy the `dist/Cell Counter` folder to use the app on a different computer with the same Windows version.

### Isolation

The app uses only its own Python, PyTorch, CUDA and cuDNN libraries. At start, it removes the system CUDA, cuDNN, TensorRT and onnxruntime folders from the search path of its own process. The system and other programs do not change. Settings > Isolation shows the libraries in use.

### Input

- One or more image folders, with all subfolders
- File names with well, field and channel, for example `localhost241119080001_t001C04f25d0.TIFF`
- Brightfield channel: `d0` by default. Microscope channel numbers start at 0.

An acquisition is one scan of the plate: folder, plate name and time point `t`. Two runs can have the same `t`. The app reads the acquisition time from the image metadata, or from the plate name. Time points sets Time (h) for each acquisition.

### Output

- `cell_counts.xlsx`: sheets Per well, Per field and Wide
- `QC/`: overlays for random fields per well
- Plots over Time (h), when there is more than one Time (h) value
- `run_settings.json`: settings, model, device and acquisitions of the run

### Tests

```
runtime\venv\Scripts\python.exe -m unittest discover -s tests -v
```
