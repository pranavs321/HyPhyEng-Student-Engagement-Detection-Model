#!/bin/bash
# ============================================================
# Multimodal Engagement System — Mac Setup Script
# Run once: bash setup.sh
# ============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/venv_mac"

echo "=== Multimodal Engagement System Setup ==="
echo "Project: $PROJECT_DIR"

# Remove broken Windows venv if present
if [ -d "$PROJECT_DIR/venv" ] && [ -f "$PROJECT_DIR/venv/Lib/site-packages/colorama/__init__.py" ]; then
    echo "[1/5] Removing old Windows venv..."
    rm -rf "$PROJECT_DIR/venv"
fi

# Create fresh Mac venv
echo "[2/5] Creating Mac virtual environment..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "[3/5] Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install core requirements (exclude pyVHR for now — needs special install)
echo "[4/5] Installing dependencies..."
pip install numpy pandas scipy scikit-learn tqdm
pip install opencv-python mediapipe
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm
pip install matplotlib seaborn plotly
pip install flask
pip install shap

# pyVHR (optional, for rPPG) — install separately as it can fail
echo "[5/5] Attempting pyVHR install (rPPG — optional)..."
pip install pyVHR || echo "  [WARN] pyVHR install failed — rPPG will use fallback CHROM implementation."

echo ""
echo "=== Setup Complete! ==="
echo "Activate with: source $VENV_DIR/bin/activate"
echo "Then run:      python src/run_pipeline.py --smoke-test"
