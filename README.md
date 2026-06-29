<div align="center">

# 🧵 AI Fabric Inspector

### Real-Time Fabric Defect Detection using YOLOv8m Instance Segmentation

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19+-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![YOLOv8](https://img.shields.io/badge/YOLOv8m--seg-Ultralytics-FF6B35?style=for-the-badge)](https://ultralytics.com)
[![License](https://img.shields.io/badge/License-CC_BY_4.0-green?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)

**seg mAP@50 → 91.64% &nbsp;|&nbsp; 223 Test Images &nbsp;|&nbsp; 4 Defect Classes &nbsp;|&nbsp; ~RTX 3050 Trained**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Backend Setup](#1-backend-setup)
  - [Frontend Setup](#2-frontend-setup)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [API Reference](#-api-reference)
- [Dataset](#-dataset)
- [Defect Classes](#-defect-classes)

---

## 🔍 Overview

**AI Fabric Inspector** is an end-to-end automated visual inspection system for the textile industry. It combines a fine-tuned **YOLOv8m instance segmentation** model with a **FastAPI** backend and a **React + Vite** web interface to detect and localize four categories of fabric defects in real time.

The system accepts a fabric image upload, runs inference, and returns:
- A color-annotated image with **segmentation masks** and **bounding boxes**
- Per-detection **class labels** and **confidence scores**
- A binary **PASS / DEFECTED** verdict
- Inference latency in milliseconds

This project was developed as an **FYP (Final Year Project)** targeting industrial-grade detection accuracy (≥ 90% seg mAP@50) under a consumer GPU constraint (NVIDIA RTX 3050, 4 GB VRAM).

---

## 🎬 Demo

> Upload a fabric image → get instant defect annotations with segmentation masks.

| Input | Annotated Output |
|-------|-----------------|
| Raw fabric scan | Masks + labels overlaid per defect |

The web UI includes three pages:
- **Landing Page** — project introduction
- **Dashboard** — live inference interface (drag & drop image upload)
- **Journey Page** — training & methodology walkthrough

---

## 📊 Model Performance

Evaluated on **223 held-out test images** (never seen during training):

| Metric | Score |
|--------|-------|
| **Box mAP@50** | **91.41%** |
| **Seg mAP@50** *(primary)* | **91.64%** |
| **Seg mAP@50:95** | **57.54%** |

### Per-Class AP@50 (Segmentation)

| Class | AP@50 | Precision | Recall |
|-------|-------|-----------|--------|
| 🟢 **Hole** | **95.02%** | 95.62% | 91.04% |
| 🔵 **Knot** | **87.12%** | 90.75% | 84.09% |
| 🔴 **Line** | **91.87%** | 100.00% | 83.10% |
| 🟡 **Stain** | **92.56%** | 88.01% | 87.69% |

> All 4 classes exceed or approach the **90% AP@50 target**, with Line achieving perfect precision (1.00).

---

## 📁 Project Structure

```
AI-FabricInspector/
│
├── main.py                        # FastAPI backend — inference API server
├── data_fixed.yaml                # Dataset config (absolute paths for Ultralytics)
│
├── train and eval code/
│   ├── train.py                   # Full training script with hyperparameter docs
│   └── evaluate.py                # Test-set evaluation script
│
├── evaluation/
│   ├── test_metrics.json          # Final evaluation results (mAP, P, R per class)
│   ├── per_class_ap50.png         # Bar chart — per-class AP@50 visualization
│   ├── test_predictions.png       # Visual sample of test-set predictions
│   └── test_results/              # Full inference outputs on test set
│
└── fabric-defect-ui/              # React + Vite frontend
    ├── src/
    │   ├── pages/
    │   │   ├── Landing.jsx        # Home / introduction page
    │   │   ├── Dashboard.jsx      # Live inference page
    │   │   └── Journey.jsx        # Training methodology walkthrough
    │   ├── components/
    │   │   └── Navbar.jsx
    │   ├── App.jsx
    │   └── main.jsx
    ├── package.json
    └── vite.config.js
```

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Model** | YOLOv8m-seg (Ultralytics), pretrained on COCO |
| **Backend** | FastAPI, OpenCV, NumPy, Pillow |
| **Frontend** | React 19, Vite 8, TailwindCSS, Framer Motion |
| **HTTP Client** | Axios |
| **File Upload** | react-dropzone |
| **Routing** | React Router DOM v7 |
| **Training** | PyTorch + CUDA, AdamW optimizer, AMP |
| **Dataset** | Roboflow — fabric-jptqu v3 (CC BY 4.0) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- NVIDIA GPU with CUDA (for inference; CPU works but is slower)
- Trained model weights: `best.pt` (from your training run)

---

### 1. Backend Setup

```bash
# Clone the repository
git clone https://github.com/your-username/AI-FabricInspector.git
cd AI-FabricInspector

# Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# Install dependencies
pip install fastapi uvicorn ultralytics opencv-python pillow numpy

# Update the model path in main.py
# MODEL_PATH = r"path\to\your\best.pt"

# Run the API server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be live at `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

---

### 2. Frontend Setup

```bash
cd fabric-defect-ui

# Install dependencies
npm install

# Start the dev server
npm run dev
```

The UI will be live at `http://localhost:5173`

> **Note:** The frontend expects the backend at `http://localhost:8000`. Make sure both are running simultaneously.

---

## 🏋️ Training

The training script is fully documented with inline explanations for every hyperparameter:

```bash
cd "train and eval code"
python train.py
```

**Key training configuration:**

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Model | `yolov8m-seg.pt` | Best capacity/VRAM tradeoff for RTX 3050 4GB |
| Image size | `640×640` | Standard YOLOv8 input; fits in 4 GB VRAM |
| Batch size | `8` | ~3.8 GB VRAM usage with AMP enabled |
| Epochs | `150` (early stop @ patience=25) | Sufficient for convergence |
| Optimizer | `AdamW`, lr=0.001 | Ideal for fine-tuning pretrained weights |
| AMP | `True` | Saves ~30% VRAM, speeds up ~20% |
| Augmentation | Mosaic + Copy-Paste + Flips + HSV | Fabric-specific augmentation strategy |

**Output:** weights saved to `runs/fabric_yolov8m_v1/weights/best.pt`

---

## 📈 Evaluation

```bash
cd "train and eval code"
python evaluate.py
```

Results are saved to `evaluation/`:
- `test_metrics.json` — numerical mAP, precision, recall per class
- `per_class_ap50.png` — bar chart visualization
- `test_predictions.png` — visual inference output on test images

---

## 🌐 API Reference

### `GET /health`
Returns model status and class names.

```json
{
  "status": "ok",
  "model": "yolov8m-seg",
  "classes": {"0": "Hole", "1": "Knot", "2": "Line", "3": "Stain"}
}
```

---

### `POST /predict`
Upload a fabric image and receive defect annotations.

**Request:** `multipart/form-data` with field `file` (image)

**Response:**
```json
{
  "inference_time_ms": 42,
  "image_base64": "<base64-encoded annotated JPEG>",
  "detections": [
    {
      "class": "Hole",
      "confidence": 0.921,
      "bbox": [120, 45, 280, 190]
    }
  ],
  "verdict": "Defected"
}
```

| Field | Description |
|-------|-------------|
| `inference_time_ms` | Model inference latency |
| `image_base64` | Annotated image with masks and labels |
| `detections` | List of detected defects with class, confidence, bbox |
| `verdict` | `"PASS"` if no defects, `"Defected"` otherwise |

---

## 🗂 Dataset

- **Source:** [Roboflow Universe — fabric-jptqu v3](https://universe.roboflow.com/fabric-cugp4/fabric-jptqu/dataset/3)
- **License:** CC BY 4.0
- **Classes:** 4 (Hole, Knot, Line, Stain)
- **Split:** Train / Validation / Test (standard Roboflow split)
- **Test set size:** 223 images

---

## 🎯 Defect Classes

| Class | Color (UI) | Description |
|-------|-----------|-------------|
| **Hole** 🟣 | Indigo | Missing material — physical tear or puncture in fabric |
| **Knot** 🟣 | Violet | Fiber knot — raised lump in the weave |
| **Line** ⬜ | Slate | Linear streak — broken thread or weaving artifact |
| **Stain** 🟢 | Green | Surface contamination — oil, dye, or foreign substance |

---

<div align="center">

Made with ❤️ for the Textile Industry &nbsp;|&nbsp; YOLOv8 × FastAPI × React

</div>
