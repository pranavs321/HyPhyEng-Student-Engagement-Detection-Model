<div align="center">

# 🧠 HyPhyEng

### Hybrid Neuro-Physiological Framework for Real-Time Student Engagement Detection

*Addressing Class Imbalance Through Deterministic PERCLOS Overrides*

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DAiSEE](https://img.shields.io/badge/Dataset-DAiSEE-green.svg)](https://people.iith.ac.in/vin101/daisee.html)

</div>

---

## 📌 Overview

**HyPhyEng** is a 6-layer multimodal deep learning pipeline that detects student engagement from standard webcam video. Unlike purely end-to-end approaches, it bridges the gap between abstract neural network representations and deterministic human physiology — forcing the model to acknowledge biophysical evidence when it is uncertain.

**Key Insight:** Deep learning models trained on heavily imbalanced datasets (like DAiSEE's 19:1 engaged-to-disengaged ratio) consistently suffer from *majority-class collapse*. HyPhyEng addresses this by introducing a **Deterministic PERCLOS Override System** that applies rule-based physiological corrections within the neural network's probabilistic uncertainty zone.

### 🏗️ Architecture at a Glance

```
┌──────────────────────────────────────────────────────────────────────┐
│                     HyPhyEng 6-Layer Pipeline                       │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  LAYER 1 ─► Data Ingestion (DAiSEE binary consolidation)            │
│      │                                                               │
│  LAYER 2 ─► Preprocessing (MediaPipe + rPPG + Optical Flow)        │
│      │      → EAR, MAR, Head Pose, Gaze, BVP, Flow                 │
│      │      → Output: (30, 12) raw features per video               │
│      │                                                               │
│  LAYER 3 ─► Feature Engineering (Rolling Stats + FFT)               │
│      │      → 58-dimensional temporal tensor per video              │
│      │                                                               │
│  LAYER 4 ─► Deep Model (EfficientNetB0 + BiLSTM + Attention)       │
│      │      → Focal Loss (α=0.80, γ=2.5) + SMA oversampling        │
│      │      → Output: p(Engaged) ∈ [0, 1]                          │
│      │                                                               │
│  LAYER 5 ─► PERCLOS Override + Evaluation                           │
│      │      → Hard overrides (PERCLOS, micro-sleep, face absence)   │
│      │      → Soft boosts (tiered signal ensemble)                  │
│      │                                                               │
│  LAYER 6 ─► Dashboard (Flask + Plotly.js)                           │
│             → Real-time instructor feedback                          │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Results

### Overall Performance on DAiSEE Test Set

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **82.5%** |
| **Engaged F1-Score** | **0.903** |
| **Disengaged F1-Score** | 0.138 |
| **Weighted F1-Score** | 0.865 |
| **ROC-AUC** | 0.672 |
| **MCC** | 0.082 |

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Disengaged | 0.091 | 0.282 | 0.138 | 85 |
| Engaged | 0.958 | 0.854 | 0.903 | 1,638 |
| **Macro Avg** | **0.525** | **0.568** | **0.520** | **1,723** |

### PERCLOS Override Impact

| Metric | Before Override | After Override | Net Change |
|--------|----------------|----------------|------------|
| True Positives (Disengaged) | 42 | 45 | **+3** |
| False Negatives (Missed) | 43 | 40 | **-3** |
| False Positives (Alarms) | 487 | 492 | +5 |
| True Negatives (Engaged) | 1,151 | 1,146 | -5 |

### Ablation Study

| Model Configuration | Accuracy | Disengaged F1 |
|---------------------|----------|---------------|
| Baseline (EffNetB0 Spatial Only) | 68.2% | 0.000 |
| + BiLSTM (Temporal Pooling) | 74.5% | 0.041 |
| + Focal Loss & SMA Oversampling | 81.2% | 0.115 |
| **+ PERCLOS Override (Full HyPhyEng)** | **82.5%** | **0.138** |

### Result Visualizations

<p align="center">
  <img src="outputs/plots/confusion_matrix.png" width="45%" alt="Confusion Matrix" />
  <img src="outputs/plots/roc_pr_curves.png" width="45%" alt="ROC & PR Curves" />
</p>
<p align="center">
  <img src="outputs/plots/confusion_matrix_before_after.png" width="60%" alt="Before vs After PERCLOS Override" />
</p>

### Comparison with State-of-the-Art

| Architecture / Method | Task Type | Accuracy (%) |
|-----------------------|-----------|:------------:|
| InceptionNet | 4-class | 46.4 |
| C3D | 4-class | 56.1 |
| LRCN | 4-class | 57.9 |
| ResNet + TCN | 4-class | 63.9 |
| EfficientNetB7 + TCN | 4-class | 64.6 |
| EfficientNetB7 + BiLSTM | 4-class | 66.4 |
| EfficientNetB7 + LSTM | 4-class | 67.5 |
| ViBED-Net + LSTM | 4-class | 73.4 |
| SVD + CNN + SMOTE | 4-class | 78.0 |
| **Ours (EffNetB0+BiLSTM+PERCLOS)** | **Binary** | **82.5** |

> ⚠️ **Note:** Direct numeric comparison is cautioned due to our binary formulation (a necessary step to make minority recall viable in real-world deployments).

---

## 🗂️ Repository Structure

```
HyPhyEng-Student-Engagement-Detection-Model/
│
├── config.py                          # Central configuration (paths, hyperparams, thresholds)
├── requirements.txt                   # Python dependencies
├── setup.sh                           # Mac environment setup script
├── test_perclos.py                    # PERCLOS override integration tests
│
├── src/
│   ├── __init__.py
│   ├── layer1_data_loader.py          # DAiSEE data loading & binary consolidation
│   ├── layer2_preprocessing.py        # MediaPipe FaceMesh + rPPG + optical flow
│   ├── layer3_feature_engineering.py   # 58-dim feature tensor (rolling stats + FFT)
│   ├── layer4_model.py                # EfficientNetB0 + BiLSTM + Attention + Focal Loss
│   ├── layer5_validation.py           # Evaluation, confusion matrix, ROC/PR curves
│   ├── perclos_override.py            # 🎯 Deterministic PERCLOS Override System (V3)
│   ├── run_pipeline.py                # Master orchestrator for all 6 layers
│   ├── run_4class.py                  # 4-class variant of the model
│   ├── threshold_sweep.py             # Decision threshold sensitivity analysis
│   ├── tsne_visualization.py          # t-SNE latent space visualization
│   └── regression_eval.py             # Continuous engagement regression metrics
│
├── dashboard/
│   ├── app.py                         # Flask dashboard with full security stack
│   └── templates/
│       ├── index.html                 # Main dashboard UI (drag-and-drop upload)
│       └── login.html                 # Authentication page
│
├── outputs/
│   └── plots/
│       ├── confusion_matrix.png
│       ├── confusion_matrix_before_after.png
│       └── roc_pr_curves.png
│
├── docs/
│   ├── diagrams.md                    # Mermaid.js architecture diagrams
│   └── updated_paper_sections.tex     # LaTeX paper sections with results
│
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- macOS (Apple Silicon MPS) or Linux (CUDA)
- ~4GB disk space for DAiSEE dataset

### 1. Clone the Repository

```bash
git clone https://github.com/pranavs321/HyPhyEng-Student-Engagement-Detection-Model.git
cd HyPhyEng-Student-Engagement-Detection-Model
```

### 2. Set Up Environment

```bash
# Using the setup script (macOS)
chmod +x setup.sh && ./setup.sh

# Or manually
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Download the DAiSEE Dataset

Download from [IIT Hyderabad](https://people.iith.ac.in/vin101/daisee.html) and extract to `~/Desktop/DAiSEE/`:

```
~/Desktop/DAiSEE/
├── DataSet/
│   ├── Train/
│   ├── Validation/
│   └── Test/
├── Labels/
│   └── AllLabels.csv
└── README.txt
```

Update `DAISEE_ROOT` in `config.py` if your path differs.

### 4. Run the Full Pipeline

```bash
# Full training + evaluation (all 6 layers)
python src/run_pipeline.py

# Quick smoke test (5 videos only)
python src/run_pipeline.py --smoke-test

# Skip preprocessing (if tensors already saved)
python src/run_pipeline.py --skip-preprocess

# Skip training (load existing model)
python src/run_pipeline.py --skip-train
```

### 5. Launch the Dashboard

```bash
cd dashboard
python app.py
# Open https://localhost:5000 in your browser
# Default login: admin / admin123
```

---

## 🔬 Key Components

### Deterministic PERCLOS Override System

The core innovation of HyPhyEng. Located in [`src/perclos_override.py`](src/perclos_override.py).

**Hard Overrides** (force prediction to Disengaged):
- **PERCLOS:** EAR < 0.18 for >40% of the sequence
- **Micro-sleep:** EAR < 0.18 for >10 consecutive frames (~3.3s)
- **Face absent:** Face not detected for >60% of frames

**Soft Boosts** (uncertainty-zone only, proximity-scaled):
| Signal | Threshold | Weight |
|--------|-----------|--------|
| Low EAR (droopy eyes) | < 0.30 | 0.06 |
| High gaze aversion | > 0.22 | 0.05 |
| High head movement | pitch > 0.30 or yaw > 0.025 | 0.05 |
| Low optical flow | < 0.18 | 0.03 |
| Yawn detection | MAR > 0.60 for ≥5 frames | 0.06 |
| High blink rate | > 10 blinks per 30 frames | 0.04 |

Soft boosts only apply within the **uncertainty zone** (0.40 – 0.55) and are scaled by proximity to the decision boundary.

### Feature Extraction Pipeline

From a single RGB video stream, HyPhyEng extracts:

| Signal | Method | Dimension |
|--------|--------|-----------|
| Eye Aspect Ratio (L/R) | MediaPipe FaceMesh geometry | 2 |
| Mouth Aspect Ratio | MediaPipe landmarks | 1 |
| Head Pose (pitch, yaw, roll) | solvePnP 3D→2D projection | 3 |
| Gaze Direction (yaw, pitch) | Iris center tracking | 2 |
| Blood Volume Pulse (rPPG) | CHROM method on forehead ROI | 1 |
| Optical Flow | Farnebäck dense flow magnitude | 1 |
| Face Detection Flag | MediaPipe confidence | 1 |
| Frame Index (normalized) | Position in sequence | 1 |
| **Raw features per frame** | | **12** |
| **Engineered features per frame** | Rolling stats + FFT + behavioral | **58** |

---

## ⚙️ Configuration

All hyperparameters are centralized in [`config.py`](config.py):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `FRAMES_PER_VIDEO` | 30 | Temporal resolution per video |
| `EFFICIENTNET_MODEL` | `efficientnet_b0` | Spatial encoder (frozen) |
| `LSTM_HIDDEN` | 256 | BiLSTM hidden units |
| `LSTM_LAYERS` | 2 | BiLSTM depth |
| `DROPOUT` | 0.3 | Dropout rate |
| `BATCH_SIZE` | 4 | Training batch size |
| `LEARNING_RATE` | 1e-4 | AdamW learning rate |
| `FOCAL_ALPHA` | 0.80 | Focal loss class weight |
| `FOCAL_GAMMA` | 2.5 | Focal loss focusing parameter |
| `DECISION_THRESHOLD` | 0.40 | Binary decision boundary |
| `UNCERTAINTY_ZONE` | [0.40, 0.50] | Override application zone |

---

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{pranav2026hyphyeng,
  title={Hybrid Neuro-Physiological Framework for Real-Time Student Engagement 
         Detection: Addressing Class Imbalance Through Deterministic PERCLOS Overrides},
  author={Pranav, S},
  journal={IEEE Transactions on Affective Computing},
  year={2026},
  note={Under Review}
}
```

---

## 🙏 Acknowledgments

- [DAiSEE Dataset](https://people.iith.ac.in/vin101/daisee.html) — Gupta et al., IIT Hyderabad
- [EfficientNet](https://arxiv.org/abs/1905.11946) — Tan & Le, Google Brain
- [MediaPipe](https://mediapipe.dev/) — Google
- [PERCLOS Standard](https://rosap.ntl.bts.gov/view/dot/16212) — Dinges & Grace, FHWA

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <b>Built by Pranav S</b> · Amrita Vishwa Vidyapeetham · Department of CSE
</div>
