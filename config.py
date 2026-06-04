"""
config.py — Central configuration for the Multimodal Engagement System.
Edit the paths here to match your machine. Everything else auto-adapts.
"""
import os

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
# Root of the DAiSEE dataset — actual structure on this machine
DAISEE_ROOT = os.path.expanduser("~/Desktop/DAiSEE")

# Subfolders within DAiSEE
DAISEE_TRAIN  = os.path.join(DAISEE_ROOT, "DataSet", "Train")
DAISEE_VAL    = os.path.join(DAISEE_ROOT, "DataSet", "Validation")
DAISEE_TEST   = os.path.join(DAISEE_ROOT, "DataSet", "Test")

# Labels CSV — DAiSEE provides AllLabels.csv
LABELS_CSV    = os.path.join(DAISEE_ROOT, "Labels", "AllLabels.csv")

# Output directories (auto-created at runtime)
PROJECT_ROOT  = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR   = os.path.join(PROJECT_ROOT, "outputs")
FEATURES_DIR  = os.path.join(OUTPUTS_DIR, "features")       # Layer 2 raw tensors
ENGINEERED_DIR= os.path.join(OUTPUTS_DIR, "engineered")     # Layer 3 processed tensors
MODELS_DIR    = os.path.join(OUTPUTS_DIR, "models")         # Saved model weights
PLOTS_DIR     = os.path.join(OUTPUTS_DIR, "plots")          # Confusion matrix, ROC, etc.

# ─────────────────────────────────────────────
# LAYER 1 — DATA LOADER
# ─────────────────────────────────────────────
# Binary mapping: DAiSEE engagement labels → 0=Disengaged, 1=Engaged
BINARY_MAP = {0: 0, 1: 0, 2: 1, 3: 1}

# 4-Class settings
FOUR_CLASS_NAMES = ["Very Low", "Low", "High", "Very High"]
FOUR_CLASS_MAP = {0: 0, 1: 1, 2: 2, 3: 3}  # identity mapping

# Video extensions to look for
VIDEO_EXTS = (".avi", ".mp4", ".mov")

# ─────────────────────────────────────────────
# LAYER 2 — PREPROCESSING
# ─────────────────────────────────────────────
# How many frames to extract per video (DAiSEE clips are 10s @ 30fps = 300 frames)
# We sample evenly to keep computation manageable
FRAMES_PER_VIDEO = 30           # Temporal resolution (T dimension) — reduced to 30 for MPS compatibility
FRAME_RESIZE     = (224, 224)   # Resize frames for EfficientNet input

# MediaPipe FaceMesh
FACE_MESH_CONFIDENCE = 0.5      # min_detection_confidence

# rPPG ROI (forehead pixel bands)
RPPG_ROI_SCALE   = 0.3         # fraction of bounding box height for forehead ROI

# ─────────────────────────────────────────────
# LAYER 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────
ROLLING_WINDOW   = 5            # frames per rolling stats window (reduced for fewer frames)
ROLLING_STRIDE   = 2            # stride between windows
FOURIER_COMPONENTS = 5          # top-N Fourier coefficients to keep
SEQUENCE_LENGTH  = 30           # pad/truncate all sequences to this T

# ─────────────────────────────────────────────
# LAYER 4 — MODEL
# ─────────────────────────────────────────────
EFFICIENTNET_MODEL = "efficientnet_b0"   # timm model name (pretrained)
SPATIAL_EMBED_DIM  = 1280               # EfficientNetB0 output features
LSTM_HIDDEN        = 256                # BiLSTM hidden units (each direction)
LSTM_LAYERS        = 2
DROPOUT            = 0.3

# Training
BATCH_SIZE         = 4          # Slightly larger for better gradient estimates
LEARNING_RATE      = 1e-4         # Stable LR for LSTM+MLP (CNN stays frozen)
MAX_EPOCHS         = 50
PATIENCE           = 15           # Much more patience — minority patterns emerge slowly
NUM_CLASSES        = 2            # binary: Disengaged / Engaged

# Focal Loss
FOCAL_ALPHA        = 0.80         # Strong up-weight for Disengaged minority class
FOCAL_GAMMA        = 2.5          # Harder focus on misclassified minority examples

# ─────────────────────────────────────────────
# LAYER 5 — VALIDATION
# ─────────────────────────────────────────────
# Classification threshold (tunable via P-R curve in layer5)
DECISION_THRESHOLD = 0.40         # Lower threshold to catch more Disengaged predictions
CLASS_NAMES        = ["Disengaged", "Engaged"]

# PERCLOS Deterministic Override (post-model physiological signal check)
PERCLOS_OVERRIDE_ENABLED = True   # Toggle the override system on/off
UNCERTAINTY_ZONE_LOW     = 0.40   # Model probs in [0.40, 0.50] are "uncertain"
UNCERTAINTY_ZONE_HIGH    = 0.50   # Override is most impactful in this range

# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────
DASHBOARD_PORT   = 5000
DASHBOARD_HOST   = "0.0.0.0"
UPLOAD_FOLDER    = os.path.join(PROJECT_ROOT, "dashboard", "uploads")


def create_output_dirs():
    """Create all output directories if they don't exist."""
    for d in [OUTPUTS_DIR, FEATURES_DIR, ENGINEERED_DIR, MODELS_DIR, PLOTS_DIR, UPLOAD_FOLDER]:
        os.makedirs(d, exist_ok=True)
