# QuickMotion

**QuickMotion** is an open-source Windows desktop application and local processing pipeline for reconstructing 3D human skeletal motion from monocular video (`MP4`, `MOV`, `AVI`) and exporting industry-standard **BVH (Biovision Hierarchy)** animation files ready for tools such as Blender.

It wraps a pinned **GVHMR** world-grounded 3D motion recovery pipeline inside a local Python HTTP backend, single-job queue worker, custom **SMPL-X to BVH** skeletal retargeting adapters, and an **Electron** desktop interface featuring synchronized video and interactive 3D skeleton playback.

---

## Features

- **Desktop Workflow (Electron + Local Python Service):** Upload videos up to 2 GB (`MP4`, `MOV`, `AVI`), monitor progress, cancel or retry interrupted jobs, and preview recovered 3D skeletons alongside the original footage.
- **Content-Hash Library & Caching:** Completed captures are indexed by video SHA-256 hash and camera mode so identical uploads reuse saved outputs automatically without re-running inference.
- **Fixed & Moving Camera Support:** Supports stationary cameras as well as moving cameras (using SimpleVO trajectory estimation).
- **BVH Export with Skeletal Adapters:** Produces both a 52-joint Mixamo-style retargeted BVH (`world_retarget_m.bvh`, default UI download) with a separate T-pose reference (`reference_tpose_m.bvh`) and a full 52-joint native character BVH (`world_character_m.bvh`), using continuous ZXY Euler angle unwrapping.
- **CPU & Optional CUDA CLI Support:** The desktop application executes on local CPU by default so it runs on standard Windows laptops without a dedicated GPU, while the command-line runner (`run.py`) also supports `--device cuda` for faster 2D preprocessing on NVIDIA GPUs.

---

## Architecture

```text
QuickMotion/
├── app/
│   ├── desktop/main.cjs      # Electron main process, window lifecycle & Python backend launcher
│   ├── ui/                   # Static frontend (Home, Library, New Capture, 3D Skeleton Preview, Help)
│   ├── server.py             # Localhost authenticated HTTP API & media streaming server
│   ├── worker.py             # Single-job background queue manager & subprocess runner
│   ├── cache.py              # Persistent content-hash capture library & retry-safe storage
│   ├── validation.py         # Input container & frame-readability checks
│   ├── capabilities.py       # Local CPU / NVIDIA / CUDA environment inspection
│   └── package.json          # Electron dependency manifest
├── adapters/
│   ├── native_body.py        # 22-joint native SMPL-X forward kinematics & BVH serialization
│   ├── character_rig.py      # 52-joint character BVH geometry & export
│   ├── retarget_rig.py       # Mixamo-style 52-joint retargeting, T-pose reference & bone map
│   ├── written_preview.py    # Written BVH joint-graph reader for the 3D preview UI
│   └── smpl2bvh_io.py        # Low-level BVH text writer (ZXY Euler order)
├── run.py                    # End-to-end CLI pipeline runner & preflight checker
├── video_timing.py           # PyAV decoding, upright rotation normalization & frame staging
├── calibration.py            # Source intrinsics sidecar & focal-length resolution
├── setup.ps1                 # Automated Windows setup (FFprobe, pinned GVHMR, Python env, Electron)
├── install_ffprobe.ps1       # Verified FFprobe installer (downloads to runtime/ffmpeg)
├── download_checkpoints.py   # Verified Hugging Face checkpoint downloader (~5.56 GB)
├── CHECKPOINT_SOURCE.json    # Pinned checkpoint repository, revision & SHA-256 manifest
├── FFPROBE_SOURCE.json       # Pinned FFprobe archive & SHA-256 manifest
├── requirements.txt          # Direct Python package versions
├── requirements.lock         # Tested locked Python dependency set
└── StartQuickMotion.cmd      # Windows desktop launcher
```

---

## Prerequisites (Windows 10 / 11, 64-bit)

Before setting up the project from source, install the following tools:

1. **Git for Windows** — required to clone this repository and fetch the pinned upstream GVHMR checkout (`git` must be on `PATH`).
2. **uv (Python package & environment manager)** — install from [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/). `setup.ps1` uses `uv` to create a Python `3.12.12` virtual environment in `.venv/`.
3. **Node.js (LTS)** — provides `npm` to install Electron inside `app/`.
4. **Microsoft Visual C++ Redistributable (x64)** — required by PyTorch and native libraries on Windows (`https://aka.ms/vc14/vc_redist.x64.exe`).
5. **Disk space:** Plan at least **12–15 GB** of free space for the Python environment, Electron binaries, FFprobe, and pretrained model checkpoints (~5.56 GB for the 4 public weights plus SMPL-X).

---

## Setup Guide

### 1. Clone the repository

```powershell
git clone <your-repo-url> QuickMotion
cd QuickMotion
```

### 2. Run the environment setup script

Run `setup.ps1` from PowerShell inside the repository root. This script:
- Downloads and SHA-256-verifies `ffprobe` into `runtime/ffmpeg/`
- Clones the pinned Windows-compatible GVHMR fork into `runtime/upstream/` (`e3876097a9c4d9c1758d058d9e70c64f0cdba4c4`)
- Creates `.venv/` (Python `3.12.12`) and installs `PyTorch 2.7.1`, `torchvision 0.22.1`, and all locked dependencies
- Installs Electron UI packages in `app/` via `npm` (if `npm` is on `PATH`)
- Runs `run.py --preflight` to report remaining model files

**For standard CPU setup (matches desktop app execution):**

```powershell
.\setup.ps1 -TorchBackend cpu
```

**Or for NVIDIA CUDA 12.6 CLI acceleration (optional):**

```powershell
.\setup.ps1 -TorchBackend cu126
```

If Node.js was not installed when `setup.ps1` ran, install `app/` dependencies manually once Node.js is available:

```powershell
cd app
npm install
cd ..
```

### 3. Download the public pretrained weights

Run the verified checkpoint downloader to fetch the four public checkpoints (`~5.56 GB` total) into `assets/checkpoints/`:

```powershell
.\.venv\Scripts\python.exe download_checkpoints.py
```

This downloads and verifies SHA-256 hashes against `CHECKPOINT_SOURCE.json` for:
- `assets/checkpoints/gvhmr/gvhmr_siga24_release.ckpt`
- `assets/checkpoints/hmr2/epoch=10-step=25000.ckpt`
- `assets/checkpoints/vitpose/vitpose-h-multi-coco.pth`
- `assets/checkpoints/yolo/yolov8x.pt`

### 4. Add the licensed SMPL-X body model (manual step)

Due to third-party licensing restrictions, the SMPL-X body model cannot be bundled or automatically redistributed in this repository:

1. Register and download **SMPL-X** (`SMPLX_NEUTRAL.npz`) from the official SMPL-X portal: [https://smpl-x.is.tue.mpg.de/](https://smpl-x.is.tue.mpg.de/)
2. Place `SMPLX_NEUTRAL.npz` at the exact path below:

```text
assets/
└── checkpoints/
    ├── body_models/
    │   └── smplx/
    │       └── SMPLX_NEUTRAL.npz      <-- place licensed SMPL-X model here
    ├── gvhmr/
    │   └── gvhmr_siga24_release.ckpt
    ├── hmr2/
    │   └── epoch=10-step=25000.ckpt
    ├── vitpose/
    │   └── vitpose-h-multi-coco.pth
    └── yolo/
        └── yolov8x.pt
```

### 5. Verify setup with preflight

Confirm every Python module, `ffprobe`, public checkpoint, and `SMPLX_NEUTRAL.npz` is detected:

```powershell
.\.venv\Scripts\python.exe run.py --preflight
```

When everything is ready, the output reports `"ready": true` and exits with code `0`.

---

## Running QuickMotion

### Option A: Desktop Application

Double-click **`StartQuickMotion.cmd`** in the repository root, or launch Electron from a terminal:

```powershell
cd app
npm start
```

The Electron launcher automatically starts the authenticated local Python service (`app/server.py`), loads the desktop interface, and stores captured jobs and generated BVH outputs in `%LOCALAPPDATA%\QuickMotionGVHMR\` (or `$env:QUICKMOTION_DATA` if set).

> **Note:** The desktop UI invokes the pipeline in CPU mode (`--device cpu`) for broad compatibility. Full-video motion recovery on CPU is offline work and can take several minutes per second of footage depending on hardware.

### Option B: Command-Line Pipeline (`run.py`)

You can also run the motion recovery and BVH export pipeline directly from the command line (including optional CUDA acceleration for 2D preprocessing if you installed the `cu126` backend):

```powershell
.\.venv\Scripts\python.exe run.py `
  --video path\to\input.mp4 `
  --output runs\my_capture `
  --camera static `
  --device cpu `
  --standard-rig
```

Key flags:
- `--camera static | moving` — Choose `moving` for panning/handheld footage (uses SimpleVO).
- `--device cpu | cuda` — Preprocessing device (`cuda` requires a CUDA-enabled PyTorch install and NVIDIA GPU).
- `--standard-rig` — Exports the 52-joint Mixamo-style BVH (`world_retarget_m.bvh`), `reference_tpose_m.bvh`, `retarget_bone_map.csv`, and `world_character_m.bvh`.
- `--motion path\to\raw_motion.npz` — Re-export BVH files from an existing saved `raw_motion.npz` without re-running neural inference.

---

## Output Files & Importing into Blender

Each completed run folder contains:
- **`world_retarget_m.bvh`** — Standard 52-joint Mixamo-style skeletal animation (default file downloaded by the desktop UI; root positions and bone offsets in **metres**, rotations in **degrees**, **ZXY** Euler order).
- **`reference_tpose_m.bvh`** — Matching 1-frame T-pose reference skeleton.
- **`world_character_m.bvh`** — Full SMPL-X 52-joint native rig hierarchy.
- **`raw_motion.npz`** — Saved SMPL-X motion parameters for fast re-export.
- **`retarget_bone_map.csv`** — Bone mapping reference between exported joints and Mixamo naming conventions.

In **Blender**, use **File → Import → Motion Capture (.bvh)** with default scale `1.00` (metres) and retarget onto your target character rig.

---

## Limitations

- Single-subject capture: when multiple people appear in a frame, the tracker selects one primary track.
- Finger and facial expressions are not estimated from video; distal joints use neutral rest geometry.
- Monocular video cannot observe all hidden depth under heavy occlusion or rapid motion blur.

---

## Third-Party Credits & Licenses

- **GVHMR:** Uses the pinned Windows-compatible community port (`ryanrudes/gvhmr`, commit `e3876097a9c4d9c1758d058d9e70c64f0cdba4c4`) and public weights (`camenduru/GVHMR`).
- **SMPL-X:** Requires separate registration and acceptance of the SMPL-X license ([https://smpl-x.is.tue.mpg.de/](https://smpl-x.is.tue.mpg.de/)).
- **smpl2bvh:** Retained BVH serializer from `KosukeFukazawa/smpl2bvh` (license in `adapters/SMPL2BVH_LICENSE`).
- **Desktop UI & Fonts:** Interface layout and font licensing notices are documented in `app/NOTICE.txt` and `app/ui/assets/OFL-*.txt`.
