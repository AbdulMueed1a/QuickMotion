# QuickMotion

**Markerless video → BVH animation, on your Windows laptop.**

QuickMotion is a Windows desktop application that recovers 3D human skeletal motion from ordinary video and exports standard BVH files ready to use in Blender. No motion capture suit, no markers, no cloud upload — everything runs locally on your machine.

It uses [GVHMR](https://github.com/zju3dv/GVHMR) (a world-grounded human motion recovery model) under the hood, wrapped in a local Python service and an Electron desktop interface.

---

## What it does

1. You drop in a video (MP4, MOV, or AVI, up to 2 GB)
2. QuickMotion detects the person, estimates their 3D skeleton frame by frame, and reconstructs the full body motion in world coordinates
3. It exports a BVH file you can import directly into Blender and retarget to any character rig

The desktop app runs entirely on CPU, so it works on any standard Windows laptop. Processing is slow (a few minutes per second of footage on a mid-range machine) but requires no internet connection and no GPU.

---

## Screenshots

> _Desktop UI: job queue and 3D skeleton preview coming soon_

---

## Features

| Feature | Details |
|---|---|
| **Formats** | MP4, MOV, AVI — up to 2 GB |
| **Camera modes** | Fixed camera or moving/handheld camera (uses SimpleVO) |
| **BVH output** | 52-joint Mixamo-style rig, ZXY Euler order, metres |
| **T-pose reference** | Included alongside every animation file |
| **Job library** | Videos are hashed so identical uploads reuse saved results |
| **GPU acceleration** | Optional CUDA 12.6 support for faster 2D preprocessing |
| **Runs locally** | No internet required after setup; no data leaves your machine |

---

## Requirements

**Operating system:** Windows 10 or Windows 11 (64-bit)

**Install these before running setup:**

| Tool | Why |
|---|---|
| [Git for Windows](https://git-scm.com/downloads/win) | Clones this repo and the upstream GVHMR fork |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Creates the Python 3.12 virtual environment |
| [Node.js LTS](https://nodejs.org/) | Installs Electron for the desktop UI |
| [Visual C++ Redistributable x64](https://aka.ms/vc14/vc_redist.x64.exe) | Required by PyTorch on Windows |

**Disk space:** 12–15 GB free (Python environment + Electron + FFprobe + ~5.56 GB model weights)

---

## Setup

### 1. Clone

```powershell
git clone https://github.com/AbdulMueed1a/QuickMotion.git
cd QuickMotion
```

### 2. Run the setup script

This downloads FFprobe, clones the pinned GVHMR fork, creates `.venv/` with all Python dependencies, and installs the Electron packages.

```powershell
# CPU only (runs the desktop app)
.\setup.ps1 -TorchBackend cpu

# Optional: NVIDIA CUDA 12.6 (faster 2D preprocessing)
.\setup.ps1 -TorchBackend cu126
```

If you install Node.js after running setup, run this once to finish the Electron install:

```powershell
cd app; npm install; cd ..
```

### 3. Download the model weights (~5.56 GB)

```powershell
.\.venv\Scripts\python.exe download_checkpoints.py
```

This fetches four pretrained checkpoints from Hugging Face and verifies their SHA-256 hashes against `CHECKPOINT_SOURCE.json`:

```
assets/checkpoints/gvhmr/gvhmr_siga24_release.ckpt
assets/checkpoints/hmr2/epoch=10-step=25000.ckpt
assets/checkpoints/vitpose/vitpose-h-multi-coco.pth
assets/checkpoints/yolo/yolov8x.pt
```

### 4. Add the SMPL-X body model (manual — licensed separately)

The SMPL-X body shape model requires a free registration and cannot be bundled here.

1. Register and download `SMPLX_NEUTRAL.npz` from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/)
2. Place it at exactly this path:

```
assets/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz
```

### 5. Verify everything is ready

```powershell
.\.venv\Scripts\python.exe run.py --preflight
```

When all files are present and all modules load, this prints `"ready": true` and exits with code 0.

---

## Running QuickMotion

### Desktop app (recommended)

Double-click **`StartQuickMotion.cmd`** in the repository root.

Or from a terminal:

```powershell
cd app
npm start
```

The app starts the local Python service, opens the desktop window, and stores all outputs in `%LOCALAPPDATA%\QuickMotionGVHMR\` by default. Set `$env:QUICKMOTION_DATA` to change the storage folder.

> **Processing time:** CPU motion recovery takes a few minutes per second of footage. The app shows progress and lets you cancel or retry any job.

### Pipeline runner (`run.py`)

You can run the pipeline directly without the desktop UI:

```powershell
.\.venv\Scripts\python.exe run.py `
  --video path\to\input.mp4 `
  --output runs\my_capture `
  --camera static `
  --device cpu `
  --standard-rig
```

**Key flags:**

| Flag | Description |
|---|---|
| `--camera static \| moving` | `moving` enables SimpleVO for handheld/panning footage |
| `--device cpu \| cuda` | `cuda` requires the `cu126` PyTorch backend and an NVIDIA GPU |
| `--standard-rig` | Exports the 52-joint Mixamo-style BVH and T-pose reference |
| `--motion path\to\raw_motion.npz` | Re-exports BVH from a saved result without re-running inference |

---

## Output files

Each completed run folder contains:

| File | Description |
|---|---|
| `world_retarget_m.bvh` | **Main output.** 52-joint Mixamo-style animation (metres, ZXY Euler) |
| `reference_tpose_m.bvh` | Matching 1-frame T-pose reference |
| `world_character_m.bvh` | Full SMPL-X 52-joint native character BVH |
| `raw_motion.npz` | Saved SMPL-X parameters for fast re-export |
| `retarget_bone_map.csv` | Bone mapping between exported joints and Mixamo names |

### Importing into Blender

**File → Import → Motion Capture (.bvh)** — use scale `1.00` (the BVH is already in metres). Then retarget `world_retarget_m.bvh` onto your character rig using the bone map as a reference.

---

## Project structure

```
QuickMotion/
├── app/
│   ├── desktop/main.cjs      # Electron main process
│   ├── ui/                   # Desktop frontend (HTML/JS/CSS)
│   ├── server.py             # Local authenticated HTTP API
│   ├── worker.py             # Background job queue
│   ├── cache.py              # Content-hash job library
│   ├── validation.py         # Input video checks
│   └── capabilities.py      # CPU / CUDA environment detection
├── adapters/
│   ├── retarget_rig.py       # Mixamo-style 52-joint retargeting
│   ├── character_rig.py      # Native SMPL-X character BVH
│   ├── native_body.py        # SMPL-X forward kinematics
│   ├── written_preview.py    # BVH reader for the 3D preview UI
│   └── smpl2bvh_io.py        # BVH file writer (ZXY Euler)
├── run.py                    # Pipeline runner and preflight checker
├── video_timing.py           # Video decoding and frame staging
├── calibration.py            # Focal length and camera intrinsics
├── setup.ps1                 # Automated Windows setup script
├── download_checkpoints.py   # Verified model weight downloader
├── requirements.txt          # Direct Python dependencies
├── requirements.lock         # Locked tested dependency set
└── StartQuickMotion.cmd      # Desktop launcher shortcut
```

---

## Troubleshooting

### `git rev-parse` fails with exit code 128 on a different machine

This is a Git safe-directory error. Git blocks access to folders it did not create under your current Windows user account. Run this once in PowerShell from the QuickMotion folder:

```powershell
git config --global --add safe.directory (Resolve-Path runtime/upstream).Path.Replace('\','/')
```

Then re-run `setup.ps1`. The script also sets `-c safe.directory=...` automatically for all its own git calls, so this is only needed if you are running git manually.

### CUDA PyTorch install fails

**Do not use a separate pip install command.** Use the official setup script with the `cu126` flag:

```powershell
.\setup.ps1 -TorchBackend cu126
```

This installs `torch==2.7.1+cu126` from the official PyTorch wheel index. If a CPU PyTorch is already installed, `uv pip install` will replace it cleanly. Requirements:

- NVIDIA GPU with CUDA 12.x driver support
- At least 4 GB VRAM recommended
- ~3 GB extra disk space for CUDA wheels

If the install still fails, check the error message. Common causes: no internet, insufficient disk space, or a pip conflict from a previous partial install. Delete `.venv/` and re-run setup from scratch:

```powershell
Remove-Item -Recurse -Force .venv
.\setup.ps1 -TorchBackend cu126
```

### GPU benchmark runs all fail

The benchmark calls `run.py` which checks the pinned GVHMR commit. If the project was copied from another machine, the git safe-directory check may fail even though the code is correct. Apply the fix above first.

---

## Known limitations

- **One person per video.** When multiple people are in frame, the tracker follows one primary subject.
- **No hands or face.** Finger and facial motion are not estimated; distal joints use a neutral rest pose.
- **Depth ambiguity.** Monocular video cannot recover hidden depth under heavy occlusion or fast motion blur.
- **Windows only.** The setup scripts and paths target Windows 10/11. Linux/macOS would need manual adaptation.

---

## Third-party credits

| Component | Source |
|---|---|
| **GVHMR** | Windows-compatible fork: [`ryanrudes/gvhmr`](https://github.com/ryanrudes/gvhmr) @ `e387609`, weights: [`camenduru/GVHMR`](https://huggingface.co/camenduru/GVHMR) |
| **SMPL-X** | Max Planck Institute — requires separate registration at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) |
| **smpl2bvh** | BVH serializer adapted from [`KosukeFukazawa/smpl2bvh`](https://github.com/KosukeFukazawa/smpl2bvh) — license in `adapters/SMPL2BVH_LICENSE` |
| **Fonts** | Inter (OFL) and Istok Web (OFL) — licenses in `app/ui/assets/` |

---

## License

This repository contains original code for the desktop application, pipeline adapters, and setup tooling. Third-party components carry their own licenses as noted above. The SMPL-X body model is not included and requires separate acceptance of the SMPL-X license terms.
