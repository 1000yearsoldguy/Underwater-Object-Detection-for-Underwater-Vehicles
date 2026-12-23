# Underwater Object Detection

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00.svg)](https://tensorflow.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-5A1A8A.svg)](https://github.com/ultralytics/ultralytics)
[![SuperGradients](https://img.shields.io/badge/SuperGradients-YOLO--NAS-007ACC.svg)](https://github.com/Deci-AI/super-gradients)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Underwater Object Detection** using state-of-the-art YOLO architectures (YOLOv8 & YOLO-NAS) for marine life identification, plus image denoising preprocessing for enhanced underwater visibility.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models & Notebooks](#-models--notebooks)
- [Installation](#-installation)
- [Usage](#-usage)
- [Training Configuration](#-training-configuration)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Configuration](#-configuration)
- [Training Tips](#-training-tips)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🌊 Overview

This repository implements a complete underwater computer vision pipeline:

| Component | Framework | Purpose |
|-----------|-----------|---------|
| **YOLOv8** | Ultralytics | Fast object detection, multiple model sizes (n/s/m/l/x) |
| **YOLO-NAS** | Deci AI (SuperGradients) | NAS-optimized, quantization-ready, superior accuracy-latency tradeoff |
| **Image Denoising** | TensorFlow/Keras | Preprocessing for underwater image enhancement (noise reduction, contrast improvement) |

**Applications:** Marine biology research, underwater robotics, aquaculture monitoring, coral reef health assessment, autonomous underwater vehicles (AUVs), underwater photography enhancement.

---

## 📊 Dataset

**Source:** [Roboflow Universe - Underwater Detection](https://universe.roboflow.com/workspace-txxpz/underwater-detection)

- **Version:** underwater-1.0 (exported as YOLOv8 format)
- **Format:** YOLO (txt annotations) / COCO / VOC / Pascal VOC
- **Classes:** Fish, Coral, Turtle, Shark, and other marine organisms
- **Split:** Train / Validation / Test
- **Download:** `underwater-detection.v1-underwater-1.0.yolov8.zip`

> **Note:** Download the dataset from the link above. The notebooks expect it at `/content/drive/MyDrive/Colab Notebooks/YOLO V8/` (Colab) or `./dataset/` (local). Update paths in notebooks accordingly.

### Dataset Structure (after unzip)
```
dataset/
├── data.yaml           # Dataset configuration
├── train/
│   ├── images/         # Training images (.jpg)
│   └── labels/         # YOLO format labels (.txt)
├── valid/
│   ├── images/         # Validation images
│   └── labels/         # Validation labels
└── test/
    ├── images/         # Test images (optional)
    └── labels/         # Test labels (optional)
```

---

## 🤖 Models & Notebooks

### 1. YOLOv8 (`Yolo_V8.ipynb`)
- **Framework:** Ultralytics v8.0.20
- **Variants:** yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
- **Training:** Custom dataset with hyperparameter tuning
- **Export:** ONNX, TensorRT, CoreML, TFLite, OpenVINO
- **Platform:** Google Colab (Tesla T4 GPU) / Local Jupyter

### 2. YOLO-NAS (`Yolo_NAS.ipynb`)
- **Framework:** SuperGradients v3.5.0 (Deci AI)
- **Variants:** yolo_nas_s, yolo_nas_m, yolo_nas_l
- **Features:** Post-training quantization, TensorRT optimization, knowledge distillation
- **Architecture:** Neural Architecture Search optimized for latency/accuracy

### 3. Image Denoising (`ImageDenoising.ipynb`)
- **Framework:** TensorFlow 2.15 + Keras
- **Purpose:** Underwater image preprocessing (noise reduction, contrast enhancement)
- **Dependencies:** tensorflow, opencv-python, scikit-image, matplotlib
- **Use Case:** Pre-process images before detection for improved accuracy in turbid conditions

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- CUDA 11.8+ (for GPU training)
- 8GB+ VRAM recommended (16GB+ for YOLO-NAS large)

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/1000yearsoldguy/Underwater-Object-Detection.git
cd Underwater-Object-Detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt

# Or install per component:

# YOLOv8
pip install ultralytics==8.0.20

# YOLO-NAS
pip install super-gradients==3.5.0

# Image Denoising
pip install tensorflow==2.15.0 opencv-python scikit-image matplotlib
```

### `requirements.txt`
```txt
ultralytics==8.0.20
super-gradients==3.5.0
tensorflow==2.15.0
opencv-python>=4.8.0
scikit-image>=0.19.0
matplotlib>=3.7.0
seaborn>=0.13.0
pandas>=2.0.0
notebook>=7.0.0
pyyaml>=6.0
```

---

## 🚀 Usage

### 1. YOLOv8 Training & Inference

Open `Yolo_V8.ipynb` in Jupyter/Colab and run cells sequentially:

```python
# CLI training command
yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=100 imgsz=640 batch=16

# Or via Python API
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='data.yaml', epochs=100, imgsz=640, batch=16)
```

### 2. YOLO-NAS Training & Inference

Open `Yolo_NAS.ipynb` in Jupyter/Colab:

```python
from super_gradients.training import Trainer
from super_gradients.training.models import yolo_nas_l
from super_gradients.training.dataloaders.dataloaders import coco_detection_yolo_format_train, coco_detection_yolo_format_val

# Model setup
model = yolo_nas_l(num_classes=NUM_CLASSES, pretrained_weights="coco")

# Trainer
trainer = Trainer(experiment_name="underwater_nas", ckpt_root_dir="./checkpoints")

# Training parameters
train_params = {
    "max_epochs": 60,
    "batch_size": 16,
    "lr_mode": "cosine",
    "initial_lr": 5e-4,
    "warmup_epochs": 3,
    "loss": "PPYoloELoss",
    "optimizer": "AdamW",
    "weight_decay": 5e-4,
}

trainer.train(model=model, training_params=train_params)
```

### 3. Image Denoising Preprocessing

Open `ImageDenoising.ipynb`:

```python
# Preprocess underwater images before detection
# Supports: Gaussian noise removal, bilateral filtering, CLAHE, histogram equalization
# Integrate as preprocessing step in detection pipeline
```

### 4. Inference on Custom Images/Video

```python
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Image inference
results = model.predict(source="path/to/image.jpg", conf=0.25, save=True)

# Video inference
results = model.predict(source="path/to/video.mp4", conf=0.25, save=True)

# Real-time webcam
results = model.predict(source=0, conf=0.25, show=True)
```

---

## 🎯 Training Configuration

### YOLOv8 (from `Yolo_V8.ipynb`)
| Parameter | Value |
|-----------|-------|
| Model | yolov8n.pt → yolov8x.pt |
| Epochs | 100 (configurable) |
| Image Size | 640 |
| Batch Size | 16 |
| Optimizer | auto (SGD/AdamW) |
| Learning Rate | auto (cosine decay) |
| Augmentation | Mosaic, MixUp, HSV, Flip |
| Device | CUDA (Tesla T4 on Colab) |

### YOLO-NAS (from `Yolo_NAS.ipynb`)
| Parameter | Value |
|-----------|-------|
| Model Architecture | yolo_nas_l (also s, m) |
| Max Epochs | 60 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Initial LR | 5e-4 |
| LR Schedule | Cosine with 3-epoch warmup |
| Loss | PPYoloELoss |
| Weight Decay | 5e-4 |
| Checkpoint Dir | ./checkpoints |
| Experiment Name | NAS_RUN / underwater_nas |

---

## 📈 Results

| Model | mAP@50 | mAP@50-95 | Inference Time (T4) | Parameters | FPS (T4) |
|-------|--------|-----------|---------------------|------------|----------|
| YOLOv8n | ~XX.X% | ~XX.X% | ~X ms | 3.2M | ~XXX |
| YOLOv8s | ~XX.X% | ~XX.X% | ~X ms | 11.2M | ~XXX |
| YOLOv8m | ~XX.X% | ~XX.X% | ~X ms | 25.9M | ~XXX |
| YOLOv8l | ~XX.X% | ~XX.X% | ~X ms | 43.7M | ~XXX |
| YOLOv8x | ~XX.X% | ~XX.X% | ~X ms | 68.2M | ~XXX |
| YOLO-NAS-S | ~XX.X% | ~XX.X% | ~X ms | 4.7M | ~XXX |
| YOLO-NAS-M | ~XX.X% | ~XX.X% | ~X ms | 20.1M | ~XXX |
| YOLO-NAS-L | ~XX.X% | ~XX.X% | ~X ms | 47.0M | ~XXX |

> **Note:** Replace with your actual benchmark results after training. Run `yolo val model=best.pt data=data.yaml` for evaluation.

### Sample Predictions
![Sample Detection](assets/sample_detection.jpg)

---

## 📁 Project Structure

```
Underwater-Object-Detection/
├── Yolo_V8.ipynb              # YOLOv8 training & inference
├── Yolo_NAS.ipynb             # YOLO-NAS training & inference
├── ImageDenoising.ipynb       # Underwater image preprocessing
├── Dataset Link.txt           # Roboflow dataset URL
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── data.yaml                  # Dataset config (create after download)
├── runs/                      # Training outputs (generated)
│   └── detect/
│       └── train/
│           ├── weights/
│           │   ├── best.pt
│           │   └── last.pt
│           └── results.png
├── checkpoints/               # YOLO-NAS checkpoints (generated)
└── assets/                    # Documentation images
```

---

## 🔧 Configuration

### `data.yaml` (create after downloading dataset)

```yaml
path: ./dataset              # Dataset root directory
train: train/images          # Training images (relative to path)
val: valid/images            # Validation images
test: test/images            # Test images (optional)

# Classes - update with actual class names from your dataset
names:
  0: fish
  1: coral
  2: turtle
  3: shark
  # Add remaining classes from data.yaml in downloaded dataset
```

> **Tip:** The downloaded dataset includes a `data.yaml` with correct class names. Copy it to the project root.

### Environment Variables (Colab)
```python
# In notebooks - mounts Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Dataset path (update as needed)
DATASET_PATH = '/content/drive/MyDrive/Colab Notebooks/YOLO V8/dataset'
# or for YOLO-NAS
DATASET_PATH = '/content/drive/MyDrive/Colab Notebooks/yolo-nas/dataset'
```

---

## 📝 Training Tips

1. **Data Augmentation:** Enable mosaic, mixup, HSV augmentation for better generalization
2. **Hyperparameter Tuning:** Use Ultralytics' auto-tuner: `yolo tune model=yolov8n.pt data=data.yaml epochs=30`
3. **Transfer Learning:** Start from COCO-pretrained weights for faster convergence
4. **Mixed Precision:** Enable `amp=True` (YOLOv8) / `precision=16` (YOLO-NAS) for 2x speedup
5. **Early Stopping:** Set `patience=20` (YOLOv8) / `early_stop=20` (YOLO-NAS)
6. **Freeze Backbone:** Freeze early layers for small datasets: `model.train(freeze=10)`
7. **Multi-scale Training:** Add `multi_scale=True` for robustness
8. **Class Imbalance:** Use weighted loss or oversample rare classes

### For Underwater-Specific Challenges:
- **Turbidity/Scattering:** Use ImageDenoising.ipynb as preprocessing
- **Color Distortion:** Apply white balance correction before training
- **Small Objects:** Increase `imgsz` to 1280 for tiny marine life
- **Domain Gap:** Fine-tune on target environment data

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines
- Follow PEP 8 for Python code
- Add docstrings for new functions
- Update README for new features
- Test on both YOLOv8 and YOLO-NAS pipelines
- Include Colab-compatible notebooks when adding features

---

## 📄 Publications

This work has been published at **IEEE ECCE 2025**:

- **IEEE DOI:** [10.1109/ECCE64574.2025.11013853](https://doi.org/10.1109/ECCE64574.2025.11013853)
- **Read this paper here:** [Development of Underwater Vehicle for Survey Search and Rescue](https://www.researchgate.net/publication/392214895_Development_of_Underwater_Vehicle_for_Survey_Search_and_Rescue)

---

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [Deci AI](https://github.com/Deci-AI/super-gradients) for YOLO-NAS & SuperGradients
- [Roboflow](https://roboflow.com/) for dataset hosting and annotation tools
- [TensorFlow](https://tensorflow.org/) for denoising framework
- NVIDIA for GPU acceleration support
- Google Colab for free GPU compute

---

## 📞 Contact

**Md. Golam Mahmud** - [GitHub](https://github.com/1000yearsoldguy) | [LinkedIn](https://linkedin.com/in/gmnafiz)

Project Link: [https://github.com/1000yearsoldguy/Underwater-Object-Detection](https://github.com/1000yearsoldguy/Underwater-Object-Detection)

---

⭐ **Star this repo if you find it useful!**