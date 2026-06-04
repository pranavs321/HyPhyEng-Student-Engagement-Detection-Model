"""
layer3_feature_engineering.py — Layer 3: Feature Engineering & Modality Synthesis
===================================================================================
Takes the raw (T, N_features) tensors from Layer 2 and produces a richer
engineered feature tensor — still (T', N_engineered) to preserve temporal order.

Operations:
  1. Rolling window statistics (mean, std, 1st derivative)
  2. Top-5 Fourier coefficients per signal channel
  3. Behavioural aggregates (blink count, gaze-aversion count)
  4. Per-channel Z-score normalisation
  5. Pad / truncate to config.SEQUENCE_LENGTH (T')

Output: per-video .npy saved to ENGINEERED_DIR + a labels.csv master manifest.
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from scipy.stats import zscore

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Layer-2 feature column indices (must match layer2)
COL_EAR_L     = 0
COL_EAR_R     = 1
COL_MAR       = 2
COL_PITCH     = 3
COL_YAW       = 4
COL_ROLL      = 5
COL_GAZE_YAW  = 6
COL_GAZE_PIT  = 7
COL_RPPG      = 8
COL_FLOW      = 9
COL_FACE_DET  = 10
COL_FRAME_IDX = 11


# ══════════════════════════════════════════════════════════════════════
#  Rolling window statistics
# ══════════════════════════════════════════════════════════════════════

def _rolling_stats(signal: np.ndarray, window: int, stride: int) -> np.ndarray:
    """
    For a 1-D signal of length T, compute rolling (mean, std, deriv).
    Returns (T', 3) where T' = number of windows.
    """
    T = len(signal)
    rows = []
    for start in range(0, T - window + 1, stride):
        seg = signal[start: start + window]
        m   = float(np.mean(seg))
        s   = float(np.std(seg))
        d   = float(np.mean(np.diff(seg))) if len(seg) > 1 else 0.0
        rows.append([m, s, d])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((1, 3), dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════
#  Fourier coefficients
# ══════════════════════════════════════════════════════════════════════

def _fourier_features(signal: np.ndarray, n_coefs: int = 5) -> np.ndarray:
    """
    Top-N real FFT magnitude coefficients of a 1-D signal.
    Returns a flat (n_coefs,) vector.
    """
    fft_mags = np.abs(np.fft.rfft(signal))
    # Skip DC component (index 0)
    coefs = fft_mags[1: n_coefs + 1]
    # Pad if signal too short
    if len(coefs) < n_coefs:
        coefs = np.pad(coefs, (0, n_coefs - len(coefs)))
    return coefs.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════
#  Behavioural aggregates
# ══════════════════════════════════════════════════════════════════════

def _blink_count(ear: np.ndarray, threshold: float = 0.21) -> int:
    """Count blink events: frames where EAR dips below threshold."""
    below  = ear < threshold
    events = int(np.sum(np.diff(below.astype(int)) == 1))
    return events


def _gaze_aversion_count(gaze_yaw: np.ndarray, gaze_pit: np.ndarray,
                          threshold: float = 0.15) -> int:
    """
    Count frames where gaze deviated strongly from centre (|yaw| or |pitch| > threshold).
    """
    aversion = (np.abs(gaze_yaw) > threshold) | (np.abs(gaze_pit) > threshold)
    return int(np.sum(aversion))


# ══════════════════════════════════════════════════════════════════════
#  Skipped Moving Average (SMA) minority oversampling
# ══════════════════════════════════════════════════════════════════════

def sma_oversample(features_list: list, labels: list,
                   target_ratio: float = 0.5) -> tuple:
    """
    Sequence-aware oversampling for the minority (Disengaged=0) class.
    Uses Skipped Moving Average: synthesises new sequences by averaging
    pairs of existing minority sequences with a random skip pattern,
    preserving temporal continuity.

    Args:
        features_list: list of (seq_len, n_feat) np.arrays
        labels:        list of int labels (0 or 1)
        target_ratio:  desired minority fraction after oversampling

    Returns:
        Augmented (features_list, labels) with synthetic minority samples appended.
    """
    minority_idx = [i for i, l in enumerate(labels) if l == 0]
    majority_cnt = sum(1 for l in labels if l == 1)
    current_min  = len(minority_idx)

    if current_min == 0:
        print("[Layer 3] WARNING: no minority samples to oversample!")
        return features_list, labels

    desired_min = int(majority_cnt * target_ratio / (1 - target_ratio))
    n_synth     = max(0, desired_min - current_min)

    print(f"[Layer 3] SMA Oversampling: {current_min} → {current_min + n_synth} Disengaged samples")

    synthetic_feats  = []
    synthetic_labels = []

    rng = np.random.default_rng(42)
    for _ in range(n_synth):
        # Pick two random minority sequences
        i, j = rng.choice(minority_idx, size=2, replace=True)
        seq_a = features_list[i]
        seq_b = features_list[j]
        T, F  = seq_a.shape

        # Skipped window: mix with a random skip stride 1-3
        skip   = rng.integers(1, 4)
        synth  = np.zeros_like(seq_a)
        for t in range(T):
            src_t = min(t + skip, T - 1)
            synth[t] = 0.5 * seq_a[t] + 0.5 * seq_b[src_t]

        synthetic_feats.append(synth)
        synthetic_labels.append(0)

    return features_list + synthetic_feats, labels + synthetic_labels


# ══════════════════════════════════════════════════════════════════════
#  Per-video engineering
# ══════════════════════════════════════════════════════════════════════

def engineer_video_features(raw_tensor: np.ndarray) -> np.ndarray:
    """
    Transform a raw (T, 12) Layer-2 tensor into an engineered feature tensor.

    Output shape:  (config.SEQUENCE_LENGTH, N_engineered)

    N_engineered = rolling_stats_channels + fourier_channels + aggregate_scalars
    """
    T = raw_tensor.shape[0]

    # ── A. Rolling statistics for key signals ─────────────────────
    win    = config.ROLLING_WINDOW
    stride = config.ROLLING_STRIDE

    roll_channels = []
    for col in [COL_EAR_L, COL_EAR_R, COL_MAR, COL_PITCH, COL_YAW,
                COL_ROLL, COL_GAZE_YAW, COL_GAZE_PIT, COL_RPPG, COL_FLOW]:
        sig  = raw_tensor[:, col]
        rs   = _rolling_stats(sig, win, stride)   # (T', 3)
        roll_channels.append(rs)

    # Align all rolling arrays to the same T' (shortest)
    T_prime = min(r.shape[0] for r in roll_channels)
    roll_mat = np.concatenate([r[:T_prime] for r in roll_channels], axis=1)
    # roll_mat shape: (T', 30)

    # ── B. Fourier features (global, replicated across T') ─────────
    n_fc   = config.FOURIER_COMPONENTS
    f_vecs = []
    for col in [COL_EAR_L, COL_EAR_R, COL_RPPG, COL_FLOW, COL_MAR]:
        fv = _fourier_features(raw_tensor[:, col], n_coefs=n_fc)
        f_vecs.append(fv)
    fourier_global = np.concatenate(f_vecs)   # (25,)
    # Tile to match temporal dimension
    fourier_tiled  = np.tile(fourier_global, (T_prime, 1))  # (T', 25)

    # ── C. Behavioural aggregates (scalars, tiled) ─────────────────
    ear_mean = raw_tensor[:, [COL_EAR_L, COL_EAR_R]].mean(axis=1)
    blinks   = _blink_count(ear_mean)
    gazes    = _gaze_aversion_count(raw_tensor[:, COL_GAZE_YAW],
                                    raw_tensor[:, COL_GAZE_PIT])
    face_rate = float(raw_tensor[:, COL_FACE_DET].mean())

    agg = np.array([[blinks / (T + 1e-6),
                     gazes  / (T + 1e-6),
                     face_rate]], dtype=np.float32)
    agg_tiled = np.tile(agg, (T_prime, 1))  # (T', 3)

    # ── D. Concatenate all features ─────────────────────────────────
    engineered = np.concatenate([roll_mat, fourier_tiled, agg_tiled], axis=1)
    # Shape: (T', 30 + 25 + 3) = (T', 58)

    # ── E. Z-score normalise per feature channel ────────────────────
    col_std = engineered.std(axis=0)
    col_std[col_std < 1e-6] = 1.0   # avoid division by zero for constant cols
    engineered = (engineered - engineered.mean(axis=0)) / col_std

    # ── F. Pad / truncate to SEQUENCE_LENGTH ────────────────────────
    S = config.SEQUENCE_LENGTH
    if T_prime >= S:
        engineered = engineered[:S]
    else:
        pad = np.zeros((S - T_prime, engineered.shape[1]), dtype=np.float32)
        engineered = np.vstack([engineered, pad])

    return engineered.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════
#  Batch runner
# ══════════════════════════════════════════════════════════════════════

def engineer_batch(layer2_samples: list,
                   oversample: bool = True,
                   overwrite:  bool = False) -> tuple:
    """
    Run Layer-3 engineering over the list from Layer-2 preprocessing.

    Args:
        layer2_samples: list of (raw_npy_path, label)
        oversample:     apply SMA oversampling to minority class
        overwrite:      re-compute even if output already exists

    Returns:
        (engineered_tensors, labels) where engineered_tensors is a list of
        np.arrays of shape (SEQUENCE_LENGTH, N_engineered)
    """
    os.makedirs(config.ENGINEERED_DIR, exist_ok=True)

    tensors = []
    labels  = []
    paths   = []

    for raw_path, label in tqdm(layer2_samples, desc="[Layer 3] Feature Engineering"):
        stem     = os.path.splitext(os.path.basename(raw_path))[0]
        out_path = os.path.join(config.ENGINEERED_DIR, f"{stem}_eng.npy")
        paths.append(out_path)

        if os.path.exists(out_path) and not overwrite:
            eng = np.load(out_path)
        else:
            try:
                raw = np.load(raw_path)
                eng = engineer_video_features(raw)
                np.save(out_path, eng)
            except Exception as e:
                print(f"[Layer 3] ERROR on {stem}: {e}")
                eng = np.zeros((config.SEQUENCE_LENGTH, 58), dtype=np.float32)

        tensors.append(eng)
        labels.append(label)

    print(f"[Layer 3] Engineered {len(tensors)} tensors. Shape: {tensors[0].shape if tensors else 'N/A'}")

    # SMA oversampling
    if oversample:
        tensors, labels = sma_oversample(tensors, labels)
        print(f"[Layer 3] After SMA oversampling: {len(tensors)} total samples")

    # Save master manifest CSV
    manifest = pd.DataFrame({
        "path": paths,
        "label": labels[:len(paths)],
    })
    manifest_path = os.path.join(config.ENGINEERED_DIR, "manifest.csv")
    manifest.to_csv(manifest_path, index=False)

    return tensors, labels


if __name__ == "__main__":
    config.create_output_dirs()
    import os
    from layer2_preprocessing import preprocess_batch
    from layer1_data_loader   import DAiSEELoader

    loader  = DAiSEELoader("train", max_videos=5)
    l2      = preprocess_batch(list(loader))
    tensors, labels = engineer_batch(l2, oversample=False)
    print(f"\nSample engineered shape: {tensors[0].shape}")
    print(f"Labels: {labels}")
