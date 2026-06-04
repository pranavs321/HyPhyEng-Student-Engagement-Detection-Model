"""
layer2_preprocessing.py — Layer 2: Preprocessing & High-Fidelity Signal Isolation
===================================================================================
For each DAiSEE video clip, this layer extracts three pseudo-multimodal streams:

  Stream A — Visual/Spatial:
      MediaPipe FaceLandmarker Tasks API (478 landmarks) → EAR, MAR, head-pose per frame

  Stream B — Ocular/Gaze (simulated eye-tracking):
      Iris-centre landmarks → gaze yaw/pitch proxy per frame

  Stream C — Physiological (simulated self-report rPPG):
      Chrominance-based (CHROM) rPPG on forehead ROI → Blood Volume Pulse signal

  Bonus — Micro-expression proxy:
      Dense optical flow magnitude between consecutive frames

Output: per-video numpy tensor of shape (T, N_features) saved to FEATURES_DIR.
        NO temporal averaging — every frame is preserved as its own row.

Requires: outputs/face_landmarker.task (auto-downloaded if missing)
"""

import os
import sys
import math
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# ── MediaPipe new Tasks API (0.10+) ─────────────────────────────
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core import base_options as mp_base_options
    MEDIAPIPE_OK = True
except ImportError:
    MEDIAPIPE_OK = False
    print("[Layer 2] WARNING: mediapipe not installed — face features will be zeros.")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Landmark model bundle path
LANDMARKER_MODEL = os.path.join(config.OUTPUTS_DIR, "face_landmarker.task")

# Feature dimension
N_FEATURES = 12  # EAR_L, EAR_R, MAR, head_pitch, head_yaw, head_roll,
                 # gaze_yaw, gaze_pitch, rppg_norm, flow_mag, face_detected, frame_idx_norm


# ══════════════════════════════════════════════════════════════════
#  Auto-download model if needed
# ══════════════════════════════════════════════════════════════════

def _ensure_model():
    if os.path.exists(LANDMARKER_MODEL):
        return True
    print(f"[Layer 2] Downloading face landmarker model → {LANDMARKER_MODEL}")
    os.makedirs(os.path.dirname(LANDMARKER_MODEL), exist_ok=True)
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    import urllib.request
    try:
        urllib.request.urlretrieve(url, LANDMARKER_MODEL)
        print(f"[Layer 2] Model downloaded OK ({os.path.getsize(LANDMARKER_MODEL)//1024}KB)")
        return True
    except Exception as e:
        print(f"[Layer 2] WARNING: Could not download model: {e} — face features will be zeros.")
        return False


# ══════════════════════════════════════════════════════════════════
#  FaceLandmarker factory (Tasks API)
# ══════════════════════════════════════════════════════════════════

def _make_face_landmarker():
    """Create a mediapipe FaceLandmarker (new Tasks API, 0.10+)."""
    if not MEDIAPIPE_OK:
        return None
    if not _ensure_model():
        return None
    try:
        base_opts = mp_base_options.BaseOptions(model_asset_path=LANDMARKER_MODEL)
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=config.FACE_MESH_CONFIDENCE,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        return mp_vision.FaceLandmarker.create_from_options(opts)
    except Exception as e:
        print(f"[Layer 2] FaceLandmarker init error: {e}")
        return None


# ══════════════════════════════════════════════════════════════════
#  Landmark indices (MediaPipe 478-point face mesh)
# ══════════════════════════════════════════════════════════════════
L_EYE_TOP    = 159;  L_EYE_BOT   = 145
L_EYE_LEFT   = 33;   L_EYE_RIGHT = 133
R_EYE_TOP    = 386;  R_EYE_BOT   = 374
R_EYE_LEFT   = 362;  R_EYE_RIGHT = 263
MOUTH_TOP    = 13;   MOUTH_BOT   = 14
MOUTH_LEFT   = 78;   MOUTH_RIGHT = 308
NOSE_TIP     = 1;    CHIN        = 199;  FOREHEAD = 10
L_IRIS       = 468;  R_IRIS      = 473


# ══════════════════════════════════════════════════════════════════
#  Geometry helpers
# ══════════════════════════════════════════════════════════════════

def _dist(a, b) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)

def _ear(top, bot, left, right) -> float:
    return _dist(top, bot) / (_dist(left, right) + 1e-6)

def _mar(lm) -> float:
    v = _dist(lm[MOUTH_TOP], lm[MOUTH_BOT])
    h = _dist(lm[MOUTH_LEFT], lm[MOUTH_RIGHT])
    return v / (h + 1e-6)

def _head_pose(lm, w, h):
    nose  = np.array([lm[NOSE_TIP].x * w, lm[NOSE_TIP].y * h, lm[NOSE_TIP].z * w])
    chin  = np.array([lm[CHIN].x * w,     lm[CHIN].y * h,     lm[CHIN].z * w])
    fore  = np.array([lm[FOREHEAD].x * w, lm[FOREHEAD].y * h, lm[FOREHEAD].z * w])
    vv    = chin - fore
    pitch = float(np.arctan2(vv[2], vv[1]))
    yaw   = float(np.arctan2(nose[0] - (chin[0] + fore[0]) / 2, vv[1]))
    roll  = float(np.arctan2(chin[0] - fore[0], chin[1] - fore[1]))
    return pitch, yaw, roll

def _gaze(lm, w, h):
    try:
        gaze_yaw   = float((lm[L_IRIS].x + lm[R_IRIS].x) / 2) - 0.5
        gaze_pitch = float((lm[L_IRIS].y + lm[R_IRIS].y) / 2) - 0.5
        return gaze_yaw, gaze_pitch
    except Exception:
        return 0.0, 0.0


# ══════════════════════════════════════════════════════════════════
#  CHROM rPPG
# ══════════════════════════════════════════════════════════════════

def _rppg_chrom(forehead_rgb: np.ndarray, fps: float = 30.0) -> np.ndarray:
    if forehead_rgb.shape[0] < 10:
        return np.zeros(forehead_rgb.shape[0], dtype=np.float32)
    R = forehead_rgb[:, 0].astype(float)
    G = forehead_rgb[:, 1].astype(float)
    B = forehead_rgb[:, 2].astype(float)
    R_n = R / (R.mean() + 1e-6)
    G_n = G / (G.mean() + 1e-6)
    B_n = B / (B.mean() + 1e-6)
    Xs  = 3 * R_n - 2 * G_n
    Ys  = 1.5 * R_n + G_n - 1.5 * B_n
    alpha = (np.std(Xs) + 1e-6) / (np.std(Ys) + 1e-6)
    bvp   = Xs - alpha * Ys
    n     = len(bvp)
    fft   = np.fft.rfft(bvp)
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    mask  = (freqs >= 0.7) & (freqs <= 3.0)
    bvp_f = np.fft.irfft(fft * mask, n=n)
    mu, sigma = bvp_f.mean(), bvp_f.std()
    return ((bvp_f - mu) / (sigma + 1e-6)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════
#  Optical flow
# ══════════════════════════════════════════════════════════════════

def _flow_mag(frames_gray: list) -> np.ndarray:
    T   = len(frames_gray)
    mag = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        flow    = cv2.calcOpticalFlowFarneback(
            frames_gray[t-1], frames_gray[t], None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        m, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mag[t] = float(m.mean())
    return mag


# ══════════════════════════════════════════════════════════════════
#  Core per-video extractor
# ══════════════════════════════════════════════════════════════════

def extract_video_features(video_path: str) -> np.ndarray:
    """
    Full Layer-2 pipeline for one video.
    Returns np.ndarray shape (T, N_FEATURES) — NO temporal averaging.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    T            = config.FRAMES_PER_VIDEO

    sample_indices = set(np.linspace(0, max(total_frames - 1, 0), T, dtype=int).tolist())

    # Create FaceLandmarker (new Tasks API)
    landmarker = _make_face_landmarker()

    feature_rows  = []
    forehead_ts   = []
    frames_gray   = []

    frame_idx = 0
    row_idx   = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx not in sample_indices:
            frame_idx += 1
            continue

        h, w = frame.shape[:2]

        # Optical flow buffer
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (112, 112))
        frames_gray.append(gray)

        # rPPG forehead ROI
        roi_h = int(h * config.RPPG_ROI_SCALE)
        roi_w = int(w * 0.3)
        x1    = int(w * 0.35)
        roi   = frame[0: roi_h, x1: x1 + roi_w]
        if roi.size > 0:
            bgr_mean = roi.reshape(-1, 3).mean(axis=0)
            forehead_ts.append([bgr_mean[2], bgr_mean[1], bgr_mean[0]])  # BGR→RGB
        else:
            forehead_ts.append([0.0, 0.0, 0.0])

        # MediaPipe FaceLandmarker (Tasks API)
        ear_l = ear_r = mar = pitch = yaw = roll = gaze_yw = gaze_pt = 0.0
        face_ok = 0

        if landmarker is not None:
            try:
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(mp_img)

                if result.face_landmarks:
                    lm      = result.face_landmarks[0]
                    face_ok = 1
                    ear_l   = _ear(lm[L_EYE_TOP], lm[L_EYE_BOT], lm[L_EYE_LEFT],  lm[L_EYE_RIGHT])
                    ear_r   = _ear(lm[R_EYE_TOP], lm[R_EYE_BOT], lm[R_EYE_LEFT],  lm[R_EYE_RIGHT])
                    mar     = _mar(lm)
                    pitch, yaw, roll = _head_pose(lm, w, h)
                    gaze_yw, gaze_pt = _gaze(lm, w, h)
            except Exception:
                pass

        feature_rows.append([
            ear_l, ear_r, mar,
            pitch, yaw, roll,
            gaze_yw, gaze_pt,
            0.0,                    # rppg placeholder
            0.0,                    # flow placeholder
            float(face_ok),
            row_idx / max(T - 1, 1),
        ])

        row_idx   += 1
        frame_idx += 1

    cap.release()
    if landmarker is not None:
        landmarker.close()

    if not feature_rows:
        return np.zeros((config.FRAMES_PER_VIDEO, N_FEATURES), dtype=np.float32)

    features = np.array(feature_rows, dtype=np.float32)
    T_actual  = features.shape[0]

    # Fill rPPG
    fg  = np.array(forehead_ts[:T_actual], dtype=np.float32)
    bvp = _rppg_chrom(fg, fps=fps)
    features[:T_actual, 8] = bvp[:T_actual]

    # Fill optical flow
    mags = _flow_mag(frames_gray[:T_actual])
    mx   = mags.max()
    if mx > 0:
        mags /= mx
    features[:T_actual, 9] = mags[:T_actual]

    # Pad / truncate to FRAMES_PER_VIDEO
    tgt = config.FRAMES_PER_VIDEO
    if T_actual >= tgt:
        features = features[:tgt]
    else:
        pad      = np.zeros((tgt - T_actual, N_FEATURES), dtype=np.float32)
        features = np.vstack([features, pad])

    return features


# ══════════════════════════════════════════════════════════════════
#  Batch runner
# ══════════════════════════════════════════════════════════════════

def preprocess_batch(samples: list, overwrite: bool = False) -> list:
    os.makedirs(config.FEATURES_DIR, exist_ok=True)
    processed = []

    for video_path, label in tqdm(samples, desc="[Layer 2] Preprocessing"):
        stem     = os.path.splitext(os.path.basename(str(video_path)))[0]
        out_path = os.path.join(config.FEATURES_DIR, f"{stem}.npy")

        if os.path.exists(out_path) and not overwrite:
            processed.append((out_path, label))
            continue

        try:
            features = extract_video_features(str(video_path))
            np.save(out_path, features)
            processed.append((out_path, label))
        except Exception as e:
            print(f"[Layer 2] ERROR on {os.path.basename(str(video_path))}: {e}")

    ok = len(processed)
    print(f"[Layer 2] Done. {ok}/{len(samples)} tensors saved → {config.FEATURES_DIR}")
    if ok > 0:
        print(f"          Tensor shape: ({config.FRAMES_PER_VIDEO}, {N_FEATURES})  — NO temporal averaging ✓")
    return processed


if __name__ == "__main__":
    config.create_output_dirs()
    from layer1_data_loader import DAiSEELoader
    loader  = DAiSEELoader("train", max_videos=3)
    results = preprocess_batch(list(loader), overwrite=True)
    if results:
        arr = np.load(results[0][0])
        print(f"\nSample tensor shape: {arr.shape}")
        print(f"Face detection rate: {arr[:, 10].mean():.1%}")
