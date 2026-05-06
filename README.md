<div align="center">
  <img src="frontend/static/site-logo.png" alt="Traffic Sign Recognition" width="140" />

  # Traffic Sign Recognition

  Deep learning traffic sign recognition with a Python backend and a modern web UI (upload + live webcam).

  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" />
    <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" />
    <img alt="Uvicorn" src="https://img.shields.io/badge/Uvicorn-111827?logo=gunicorn&logoColor=white" />
    <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=000" />
    <img alt="HTML5" src="https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white" />
    <img alt="CSS3" src="https://img.shields.io/badge/CSS3-1572B6?logo=css3&logoColor=white" />
  </p>
</div>

---

## Highlights

- **Model**: ResNet18 fine-tuned on **GTSRB (43 classes)**
- **Modes**: upload image + live webcam inference
- **UI**: responsive, demo-friendly layout (output beside camera)

> Educational demo only — not for real driving decisions.

---

## Project structure

- `backend/`
  - `outputs/`: saved checkpoints (e.g. `best_model.pt`)
- `frontend/`
  - `index.html`, `static/styles.css`, `static/app.js`: website UI
- `data/`
  - GTSRB dataset folder (downloaded/extracted by torchvision or placed manually)

---

## Quickstart

From the repo root:

```bash
make setup
make train
make catalog
make run
```

Then open `http://127.0.0.1:8000`.

---

## Setup

Creates a local virtual environment and installs dependencies:

```bash
make setup
```

If you already have the venv, install deps only:

```bash
make install
```

---

## Train the classifier

### Default (recommended)

```bash
make train
```

This trains ResNet18 on GTSRB and writes:

- `backend/outputs/best_model.pt`
- `backend/outputs/metrics.json`
- `backend/outputs/history.json`

> Tip (macOS): if you see `torch_shm_manager ... Operation not permitted`, re-run training with a single worker
> (this project’s `make train` is the easiest path). 

---

## Build the catalog (optional but recommended)

Creates per-class reference PNGs for the UI:

```bash
make catalog
```

Outputs are stored under `backend/assets/sign_catalog/` and served by the backend at:

- `GET /api/catalog/{class_id}.png`

---

## Run the app

Starts the FastAPI server (which also serves the frontend):

```bash
make run
```

Change port:

```bash
PORT=8001 make run
```

---

## Using the web UI

### Upload mode (most accurate)

Upload a sign image and get top‑k predictions.

API used:
- `POST /api/predict` (classifier)

### Live camera mode

Webcam frames are sampled a few times per second.

- **Center-crop path**: good when the sign is centered (fast and stable)

API used:
- `POST /api/predict` (classifier)

---

## Offline / internet usage

Training/inference is **offline once assets are present locally**.

Internet is only needed to download missing assets:
- the **GTSRB dataset** (if not already in `data/`)
- **ResNet18 pretrained weights** (if not already cached)

Strict offline training (no downloads, no pretrained):

```bash
make train
```

---

## Troubleshooting

- **“No checkpoint loaded”**
  - Train first (`make train`) and then restart `make run`
  - Ensure `backend/outputs/best_model.pt` exists

- **macOS error: `torch_shm_manager ... Operation not permitted`**
  - Train with `--num-workers 0`

- **Live mode looks wrong**
  - Use **center-crop**
  - Use clearer, larger signs in frame for the demo

---

## Commands reference

- `make setup`: create venv + install deps
- `make train`: train classifier
- `make catalog`: build per-class UI catalog images
- `make run`: run server + UI
- `make infer IMAGE=/path/to/image.jpg`: CLI inference

