<div align="center">

<img src="frontend/static/site-logo.png" width="140" />

# 🚦 Traffic Sign Recognition

### Deep Learning based Traffic Sign Classification using ResNet18, FastAPI & PyTorch

A modern deep learning web application capable of recognizing and classifying traffic signs from uploaded images and live webcam feeds using a fine-tuned **ResNet18 CNN** trained on the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Uvicorn-111827?style=for-the-badge&logo=gunicorn&logoColor=white"/>
  <img src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white"/>
  <img src="https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white"/>
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black"/>
  <img src="https://img.shields.io/badge/Deep%20Learning-0A192F?style=for-the-badge"/>
</p>

</div>

---

# 📌 Overview

This project is a deep learning based **Traffic Sign Recognition System** designed to classify road traffic signs in real time using computer vision and convolutional neural networks.

The application combines:
- 🧠 Deep Learning with PyTorch
- ⚡ FastAPI backend
- 🌐 Interactive frontend UI
- 🎥 Live webcam inference
- 📷 Image upload prediction
- 📊 Explainability preview
- 🖼️ Traffic sign catalog visualization

The model is trained on the **GTSRB dataset**, containing 43 different traffic sign classes collected from real-world driving environments.

---

# ✨ Features

## 🧠 Deep Learning Classification
- ResNet18 transfer learning model
- 43 traffic sign classes
- GPU/CPU compatible inference
- Fast prediction pipeline

## 🎥 Live Webcam Recognition
- Real-time webcam classification
- Browser-based camera integration
- Continuous frame prediction

## 📷 Upload Image Prediction
- Upload any traffic sign image
- View top-k predictions
- Confidence score visualization

## 🔍 Explainability Preview
Displays the cropped image region processed by the neural network.

## 🖼️ Sign Catalog Generator
Creates reference thumbnails for every traffic sign class.

## 🌐 FastAPI Backend
REST API powered backend with lightweight deployment.

## 💻 Responsive Frontend
Modern responsive frontend built with:
- HTML
- CSS
- Vanilla JavaScript

---

# 🧠 Deep Learning Pipeline

```mermaid
flowchart LR

A[Input Image] --> B[Image Preprocessing]
B --> C[Data Augmentation]
C --> D[ResNet18 CNN]
D --> E[Feature Extraction]
E --> F[Softmax Classification]
F --> G[Predicted Traffic Sign]
```

---

# 📚 Dataset

## German Traffic Sign Recognition Benchmark (GTSRB)

The project uses the **GTSRB dataset**, a widely used benchmark dataset for traffic sign classification tasks.

### Dataset Characteristics

| Property | Value |
|---|---|
| Classes | 43 |
| Type | Multi-class Classification |
| Images | 50,000+ |
| Framework | Supervised Learning |

### Real-world Variations Included

- Lighting changes
- Motion blur
- Camera angle shifts
- Partial occlusion
- Background clutter
- Distance scaling

---

# 🏗️ Model Architecture

## Default Model: ResNet18

The classifier uses transfer learning with a pretrained ResNet18 backbone.

### Training Details

| Component | Value |
|---|---|
| Architecture | ResNet18 |
| Framework | PyTorch |
| Loss Function | Cross Entropy Loss |
| Optimizer | AdamW |
| Classes | 43 |

---

# 🔄 Data Augmentation

```mermaid
flowchart TD

A[Original Image]
A --> B[Random Rotation]
A --> C[Affine Translation]
A --> D[Random Scaling]
A --> E[Color Jitter]

B --> F[Augmented Dataset]
C --> F
D --> F
E --> F
```

---

# 📦 Generated Outputs

Training automatically generates:

```text
backend/outputs/best_model.pt
backend/outputs/metrics.json
backend/outputs/history.json
```

---

# 📁 Project Structure

```text
Traffic-Sign-Recognition/
│
├── backend/
│   ├── outputs/
│   ├── scripts/
│   └── traffic_adas/
│       ├── train.py
│       ├── model.py
│       ├── predictor.py
│       ├── main.py
│       └── infer.py
│
├── frontend/
│   ├── index.html
│   └── static/
│       ├── app.js
│       ├── styles.css
│       └── site-logo.png
│
├── data/
├── Makefile
├── requirements.txt
└── README.md
```

---

# ⚡ Quick Start

## 1️⃣ Clone Repository

```bash
git clone https://github.com/29pakhilesh/Traffic-Sign-Recognition.git
cd Traffic-Sign-Recognition
```

---

## 2️⃣ Setup Environment

```bash
make setup
```

Creates:
- local `.venv`
- installs dependencies

---

## 3️⃣ Train the Model

```bash
make train
```

### Training Workflow

```mermaid
flowchart LR

A[Load Dataset] --> B[Apply Augmentation]
B --> C[Train ResNet18]
C --> D[Validate Model]
D --> E[Save Best Checkpoint]
```

---

## 4️⃣ Build Traffic Sign Catalog

```bash
make catalog
```

Creates per-class reference images for the frontend UI.

---

## 5️⃣ Run the Web Application

```bash
make run
```

Open in browser:

```text
http://127.0.0.1:8000
```

---

# 🌐 Web Application

## 📷 Upload Mode

Upload traffic sign images and receive:
- predicted class
- confidence score
- top-k predictions

---

## 🎥 Webcam Mode

Uses browser webcam for continuous live classification.

### Recommended Usage
- Keep sign near center
- Ensure proper lighting
- Use clear sign images

---

# 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/status` | GET | Server status |
| `/api/predict` | POST | Predict traffic sign |
| `/api/catalog/{class_id}.png` | GET | Get catalog image |

---

# 🖥️ CLI Inference

Run prediction directly from terminal:

```bash
make infer IMAGE=/path/to/image.jpg
```

---

# 🌍 Offline Support

Training and inference work offline once required assets are available locally.

Internet is only needed for:
- downloading GTSRB dataset
- downloading pretrained ResNet18 weights

---

# 🛠️ Commands Reference

| Command | Purpose |
|---|---|
| `make setup` | Setup virtual environment |
| `make install` | Install dependencies |
| `make train` | Train classifier |
| `make catalog` | Build class catalog |
| `make run` | Start FastAPI server |
| `make infer IMAGE=...` | CLI inference |

---

# 🚫 Git Ignore Notes

Large/generated files excluded from GitHub:

```text
data/
backend/outputs/
backend/runs/
.venv/
```

---

# 🚀 Future Improvements

```mermaid
mindmap
  root((Future Scope))
    ONNX Export
    TensorRT Optimization
    Mobile Responsive UI
    Advanced Explainability
    Faster Real-time Inference
    Detection Pipeline
    Model Benchmark Dashboard
```