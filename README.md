---
title: Vessel Detection
sdk: gradio
app_file: app.py
python_version: 3.11
pinned: false
license: mit
---

![Multi-vessel satellite patch with detections](assets/multi-vessel-patch-detections.png)

# Vessel Detection

Gradio Space for detecting vessels in satellite imagery with a fine-tuned YOLOv8 model.

The main demo example is a multi-vessel satellite patch with 14 detections at the default confidence threshold.

## Links

- Live Space: https://huggingface.co/spaces/DefendIntelligence/vessel-detection
- Model repository: https://huggingface.co/DefendIntelligence/vessel-detection
- Direct model download: https://huggingface.co/DefendIntelligence/vessel-detection/resolve/main/models/best.pt

## Model

- Local file expected by the app: `models/best.pt`
- Checkpoint source: `train-20260417T124314Z-fad9d3ed_best.pt`
- Run source: `infer-b88a2887`
- Training name: `super-visible-y8s-newlabels-focuslite-e45`
- Family: YOLOv8s
- Main dataset: `sentinel-2-rgb`
- Local index mAP50: `0.7912`

The GitHub repository does not store `best.pt`. Use the bootstrap command below and it will download the model from Hugging Face.

## Run Locally

```bash
git clone https://github.com/anisayari/vessel-detection.git
cd vessel-detection
python run_local.py
```

Windows shortcut:

```powershell
.\start.ps1
```

macOS/Linux shortcut:

```bash
bash start.sh
```

The launcher checks the local checkpoint or retrieves it from a fixed revision.
A verified checkpoint is required before model loading, including when starting
`app.py` directly. The default launcher then creates a local `.venv`, installs
`requirements.txt` and starts Gradio on `http://127.0.0.1:7860`.

### Checkpoint integrity

For a read-only check, run `python run_local.py --verify-only`. It uses
only the Python standard library. A missing file fails locally without a
download, directory creation, package installation or server startup.
The check returns 0 for a matching file and 1 for an absent, unreadable,
changed or invalid file. It rejects symbolic links. Combining this option
with `--download-only` is a usage error (exit 2).

The check applies to the file when it is read. It does not lock the file
against subsequent edits or establish the safety of a checkpoint.

The expected file has 22,550,346 bytes and SHA-256
`db4ddd5e9603d31051dcee57a8f035180cedd30834a41da44619d8c020695cf9`.
See [the pinned release](https://huggingface.co/DefendIntelligence/vessel-detection/tree/67f6ef787f726bc874b35a96541c6b61732f699d/models).
Only use trusted checkpoints. If an existing file differs, it stays untouched.
Move it somewhere safe before retrying. The download uses a temporary file
and requires a local filesystem supporting hard links.

`--download-only` skips virtual environment setup and dependency installation.
`--skip-install` uses the existing virtual environment, or the current Python
if the environment does not exist. Both launchers forward their arguments.
Run `python -m unittest test_model_file` to test interrupted transfers, integrity
checks and reuse with offline fixtures.

Useful options:

```bash
python run_local.py --download-only
python run_local.py --skip-install
python run_local.py --host 127.0.0.1 --port 7860
```

## Use The App

1. Upload an RGB satellite image or select an example.
2. Adjust the confidence threshold if needed.
3. Click `Detect vessels`.

The app tiles large images before inference so small vessels remain visible to the model.

## Hugging Face Deployment

```bash
git init
git lfs install
git remote add origin https://huggingface.co/spaces/DefendIntelligence/vessel-detection
git add .
git commit -m "Add YOLOv8 satellite boat detector Space"
git push -u origin main
```

If the Space already exists, clone it and copy this folder's contents to the Space repository root.
