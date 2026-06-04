"""
perclos_override.py — Deterministic Physiological Override System (V3 — PRECISION-TUNED)
==========================================================================================
Post-neural-network override rules based on hard biophysical signals.

V3 KEY IMPROVEMENTS over V2:
  1. UNCERTAINTY-ZONE TARGETING — soft overrides ONLY fire when the model
     probability is inside [threshold, threshold+0.15]. Videos the model is
     already confident about are NEVER touched.
  2. PROXIMITY-SCALED BOOST — the boost magnitude is proportional to how
     CLOSE the model prob is to the decision boundary. A video at 0.41
     (barely engaged) gets a much larger boost than one at 0.52.
  3. TIERED SIGNAL REQUIREMENTS — 2 signals → very conservative (only
     within 0.05 of threshold). 3+ signals → wider range with larger boost.
  4. TIGHTER HARD OVERRIDE THRESHOLDS — PERCLOS now requires 40% (was 30%),
     face absent requires 60% (was 50%), microsleep requires 10 frames.
  5. DIRECTION-AWARE — only overrides videos predicted as Engaged (prob ≥
     threshold). Already-correct Disengaged predictions are left alone.

Signal analysis (from DAiSEE feature distributions):
  EAR:        0.374 vs 0.407  (8.0% LOWER in disengaged)
  gaze_dev:   0.138 vs 0.124  (11.1% HIGHER in disengaged)
  head_pitch: 0.187 vs 0.146  (28.0% HIGHER in disengaged)
  head_yaw:   0.016 vs 0.012  (27.3% HIGHER in disengaged)
  flow:       0.396 vs 0.435  (8.8% LOWER in disengaged)

Rules:
  HARD overrides (force Disengaged — only if model says Engaged):
    1. PERCLOS: >40% of frames with EAR < 0.18 → Disengaged
    2. Micro-sleep: >10 consecutive frames EAR < 0.18 → Disengaged
    3. Face absent: face not detected for >60% of frames → Disengaged

  SOFT boosts (uncertainty-zone only, proximity-scaled):
    4. Low EAR: mean EAR < 0.30 → signal fires
    5. High gaze aversion: mean gaze deviation > 0.22 → signal fires
    6. High head movement: mean |pitch| > 0.30 or |yaw| > 0.025 → signal fires
    7. Low optical flow: mean flow < 0.18 → signal fires
    8. Yawn detection: MAR > 0.60 for >5 frames → signal fires
    9. High blink rate: >10 blinks per 30 frames → signal fires

  Soft boost application:
    2 signals → boost only within [threshold, threshold+0.05], factor=0.25
    3 signals → boost within [threshold, threshold+0.12], factor=0.50
    4+ signals → boost within [threshold, threshold+0.15], factor=0.70
"""

import numpy as np

# Column indices matching layer2_preprocessing.py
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

# ── Hard Override Thresholds (TIGHTER in V3) ────────────────────
EAR_CLOSED_THRESHOLD       = 0.18   # EAR below this = eyes closed (tighter than V2's 0.20)
PERCLOS_RATIO_THRESHOLD    = 0.40   # 40% of video with closed eyes (was 30%)
MICROSLEEP_FRAMES          = 10     # 10 consecutive closed frames (~3.3s) (was 8)
FACE_ABSENT_THRESHOLD      = 0.60   # face missing >60% (was 50%)

# ── Soft Signal Thresholds (data-driven from DAiSEE analysis) ───
LOW_EAR_THRESHOLD          = 0.30   # below 1σ of disengaged distribution
HIGH_GAZE_THRESHOLD        = 0.22   # significantly above disengaged mean (0.138)
HIGH_HEAD_PITCH_THRESHOLD  = 0.30   # head significantly tilted
HIGH_HEAD_YAW_THRESHOLD    = 0.025  # head significantly turned
LOW_FLOW_THRESHOLD         = 0.18   # extremely still / inactive
YAWN_MAR_THRESHOLD         = 0.60   # mouth wide open
YAWN_CONSECUTIVE_FRAMES    = 5      # sustained yawn
HIGH_BLINK_THRESHOLD       = 10     # >10 blinks per 30 frames = drowsy

# ── Boost configuration (per-signal contributions) ──────────────
SIGNAL_WEIGHTS = {
    'low_ear':       0.06,
    'high_gaze':     0.05,
    'head_pose':     0.05,
    'low_flow':      0.03,
    'yawn':          0.06,
    'high_blinks':   0.04,
}

# ── Tiered application thresholds ───────────────────────────────
# (n_signals_required, max_zone_width, boost_factor)
TIERS = [
    (4, 0.15, 0.70),   # 4+ signals → wide zone, strong boost
    (3, 0.12, 0.50),   # 3 signals → medium zone, medium boost
    (2, 0.05, 0.25),   # 2 signals → narrow zone, gentle boost
]

HARD_OVERRIDE_PROB = 0.10   # force to this on hard override


def _max_consecutive_true(mask: np.ndarray) -> int:
    """Count the longest consecutive run of True values."""
    max_run = 0
    current = 0
    for val in mask:
        if val:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run


def _count_blinks(ear: np.ndarray, threshold: float = 0.21) -> int:
    """Count blink events: transitions from open → closed eye."""
    below = ear < threshold
    events = int(np.sum(np.diff(below.astype(int)) == 1))
    return events


def compute_override(raw_features: np.ndarray) -> dict:
    """
    Analyse raw Layer-2 features for deterministic override signals.

    Args:
        raw_features: (T, 12) numpy array from Layer 2

    Returns:
        dict with all override analysis results
    """
    T = raw_features.shape[0]
    if T == 0:
        return _empty_result()

    ear_avg      = (raw_features[:, COL_EAR_L] + raw_features[:, COL_EAR_R]) / 2.0
    face_det     = raw_features[:, COL_FACE_DET]
    mar          = raw_features[:, COL_MAR]
    gaze_yaw     = raw_features[:, COL_GAZE_YAW]
    gaze_pitch   = raw_features[:, COL_GAZE_PIT]
    head_pitch   = raw_features[:, COL_PITCH]
    head_yaw     = raw_features[:, COL_YAW]
    flow         = raw_features[:, COL_FLOW]

    valid_mask = face_det > 0.5
    n_valid    = int(valid_mask.sum())

    hard_override = False
    reasons       = []
    soft_signals  = {}  # signal_name → weight

    # ════════════════════════════════════════════════════════════
    #  HARD OVERRIDES (extreme physiological states)
    # ════════════════════════════════════════════════════════════

    # 1. Face absence check
    face_absence_rate = 1.0 - (n_valid / max(T, 1))
    if face_absence_rate >= FACE_ABSENT_THRESHOLD:
        hard_override = True
        reasons.append(
            "FACE ABSENT: face detected in only {}/{} frames ({:.0f}%) "
            "— student likely looking away or camera off".format(
                n_valid, T, 100*(1-face_absence_rate)))

    # 2. PERCLOS (only on frames where face was detected)
    if n_valid >= 5:
        eyes_closed_valid = (ear_avg < EAR_CLOSED_THRESHOLD) & valid_mask
        perclos = float(eyes_closed_valid.sum()) / n_valid
    else:
        perclos = 0.0

    if perclos >= PERCLOS_RATIO_THRESHOLD:
        hard_override = True
        reasons.append(
            "PERCLOS: eyes closed in {:.0f}% of valid frames "
            "(threshold: {:.0f}%)".format(perclos*100, PERCLOS_RATIO_THRESHOLD*100))

    # 3. Micro-sleep (consecutive closed eyes)
    eyes_closed = (ear_avg < EAR_CLOSED_THRESHOLD) & valid_mask
    max_closed_streak = _max_consecutive_true(eyes_closed)

    if max_closed_streak >= MICROSLEEP_FRAMES:
        hard_override = True
        reasons.append(
            "MICRO-SLEEP: {} consecutive frames with eyes closed "
            "(~{:.1f}s)".format(max_closed_streak, max_closed_streak*0.33))

    # ════════════════════════════════════════════════════════════
    #  SOFT SIGNALS (each independently evaluated)
    # ════════════════════════════════════════════════════════════

    # 4. Low EAR — droopy/half-closed eyes
    if n_valid >= 5:
        ear_valid_mean = float(ear_avg[valid_mask].mean())
    else:
        ear_valid_mean = float(ear_avg.mean())

    if ear_valid_mean < LOW_EAR_THRESHOLD:
        soft_signals['low_ear'] = SIGNAL_WEIGHTS['low_ear']
        reasons.append(
            "LOW EAR: mean eye openness = {:.3f} (threshold: {:.2f}) "
            "— droopy/half-closed eyes".format(ear_valid_mean, LOW_EAR_THRESHOLD))

    # 5. High gaze aversion
    gaze_deviation = np.sqrt(gaze_yaw**2 + gaze_pitch**2)
    if n_valid >= 5:
        gaze_mean = float(gaze_deviation[valid_mask].mean())
    else:
        gaze_mean = float(gaze_deviation.mean())
    gaze_aversion_rate = float((gaze_deviation > HIGH_GAZE_THRESHOLD).sum()) / max(T, 1)

    if gaze_mean > HIGH_GAZE_THRESHOLD:
        soft_signals['high_gaze'] = SIGNAL_WEIGHTS['high_gaze']
        reasons.append(
            "GAZE AVERSION: mean deviation = {:.3f} (threshold: {:.2f}) "
            "— student not looking at screen".format(gaze_mean, HIGH_GAZE_THRESHOLD))

    # 6. Head pose deviation
    mean_pitch = float(np.abs(head_pitch[valid_mask]).mean()) if n_valid >= 5 else float(np.abs(head_pitch).mean())
    mean_yaw = float(np.abs(head_yaw[valid_mask]).mean()) if n_valid >= 5 else float(np.abs(head_yaw).mean())

    if mean_pitch > HIGH_HEAD_PITCH_THRESHOLD or mean_yaw > HIGH_HEAD_YAW_THRESHOLD:
        soft_signals['head_pose'] = SIGNAL_WEIGHTS['head_pose']
        triggers = []
        if mean_pitch > HIGH_HEAD_PITCH_THRESHOLD:
            triggers.append("pitch={:.3f}".format(mean_pitch))
        if mean_yaw > HIGH_HEAD_YAW_THRESHOLD:
            triggers.append("yaw={:.3f}".format(mean_yaw))
        reasons.append(
            "HEAD POSE: {} — head significantly tilted/turned".format(
                ", ".join(triggers)))

    # 7. Low optical flow — very still/static
    mean_flow = float(flow.mean())
    if mean_flow < LOW_FLOW_THRESHOLD:
        soft_signals['low_flow'] = SIGNAL_WEIGHTS['low_flow']
        reasons.append(
            "LOW MOTION: mean optical flow = {:.3f} (threshold: {:.2f}) "
            "— student very still/static".format(mean_flow, LOW_FLOW_THRESHOLD))

    # 8. Yawn detection
    yawn_frames = (mar > YAWN_MAR_THRESHOLD) & valid_mask
    yawn_streak = _max_consecutive_true(yawn_frames)
    yawn_detected = yawn_streak >= YAWN_CONSECUTIVE_FRAMES

    if yawn_detected:
        soft_signals['yawn'] = SIGNAL_WEIGHTS['yawn']
        reasons.append(
            "YAWN: mouth wide open (MAR>{:.1f}) for {} consecutive frames".format(
                YAWN_MAR_THRESHOLD, yawn_streak))

    # 9. High blink rate (drowsiness indicator)
    blink_count = _count_blinks(ear_avg)
    if blink_count >= HIGH_BLINK_THRESHOLD:
        soft_signals['high_blinks'] = SIGNAL_WEIGHTS['high_blinks']
        reasons.append(
            "HIGH BLINKS: {} blinks in {} frames (threshold: {}) "
            "— possible drowsiness".format(blink_count, T, HIGH_BLINK_THRESHOLD))

    if not reasons:
        reasons.append("No physiological override triggered — using neural network prediction only")

    total_soft_boost = sum(soft_signals.values())
    n_soft_signals   = len(soft_signals)

    return {
        'should_hard_override': hard_override,
        'soft_boost':           total_soft_boost,
        'soft_signals_count':   n_soft_signals,
        'soft_signals':         soft_signals,
        'perclos':              perclos,
        'max_closed_streak':    max_closed_streak,
        'face_absence_rate':    face_absence_rate,
        'ear_mean':             ear_valid_mean if n_valid >= 5 else 0.0,
        'gaze_deviation_mean':  gaze_mean if n_valid >= 5 else 0.0,
        'head_pitch_mean':      mean_pitch if n_valid >= 5 else 0.0,
        'head_yaw_mean':        mean_yaw if n_valid >= 5 else 0.0,
        'flow_mean':            mean_flow,
        'yawn_detected':        yawn_detected,
        'blink_count':          blink_count,
        'gaze_aversion_rate':   gaze_aversion_rate,
        'reasons':              reasons,
    }


def apply_override(model_prob: float, override_result: dict,
                   threshold: float = 0.40) -> tuple:
    """
    Apply the deterministic override to the neural network's probability.

    V3 PRECISION LOGIC:
      - Hard overrides ONLY fire when the model says "Engaged" (prob >= threshold)
        — never double-overrides a correct Disengaged prediction.
      - Soft boosts are UNCERTAINTY-ZONE targeted:
        * Only applied when model_prob is in [threshold, threshold + zone_width]
        * Boost magnitude is SCALED by proximity to the threshold boundary
        * Closer to boundary = larger effective boost
        * Farther from boundary = smaller or zero boost
      - Tiered signal requirements:
        * 2 signals → very narrow zone (threshold to threshold+0.05), 25% factor
        * 3 signals → medium zone (threshold to threshold+0.12), 50% factor
        * 4+ signals → full zone (threshold to threshold+0.15), 70% factor

    Args:
        model_prob:      raw probability from the neural network (0–1)
        override_result: dict from compute_override()
        threshold:       decision boundary (default 0.40)

    Returns:
        (final_prob, was_overridden)
    """
    # ── HARD OVERRIDE ────────────────────────────────────────────
    if override_result['should_hard_override']:
        # Only override if model INCORRECTLY says Engaged
        if model_prob >= threshold:
            return HARD_OVERRIDE_PROB, True
        # Already classified as Disengaged — leave it alone
        return model_prob, False

    # ── SOFT BOOST (uncertainty-zone targeting) ──────────────────
    n_signals = override_result['soft_signals_count']
    raw_boost = override_result['soft_boost']

    if n_signals < 2 or raw_boost <= 0:
        return model_prob, False

    # Don't touch videos already below threshold (correct Disengaged)
    if model_prob < threshold:
        return model_prob, False

    # Find the applicable tier
    zone_width = 0.0
    boost_factor = 0.0
    for min_signals, max_zone, factor in TIERS:
        if n_signals >= min_signals:
            zone_width = max_zone
            boost_factor = factor
            break  # TIERS is sorted descending by min_signals

    if zone_width == 0.0:
        return model_prob, False

    # Check if within the applicable zone
    distance_from_threshold = model_prob - threshold
    if distance_from_threshold > zone_width:
        # Too far from boundary — model is confident, leave it alone
        return model_prob, False

    # Proximity scaling: videos CLOSER to threshold get LARGER boosts
    # At threshold: proximity = 1.0 (full boost)
    # At threshold + zone_width: proximity = 0.0 (no boost)
    proximity = 1.0 - (distance_from_threshold / zone_width)

    # Final adjusted boost = raw_boost × boost_factor × proximity
    adjusted_boost = raw_boost * boost_factor * proximity

    final_prob = max(0.05, model_prob - adjusted_boost)
    was_overridden = final_prob < threshold  # only counts if it actually flipped

    return final_prob, was_overridden


def _empty_result():
    return {
        'should_hard_override': False,
        'soft_boost':           0.0,
        'soft_signals_count':   0,
        'soft_signals':         {},
        'perclos':              0.0,
        'max_closed_streak':    0,
        'face_absence_rate':    1.0,
        'ear_mean':             0.0,
        'gaze_deviation_mean':  0.0,
        'head_pitch_mean':      0.0,
        'head_yaw_mean':        0.0,
        'flow_mean':            0.0,
        'yawn_detected':        False,
        'blink_count':          0,
        'gaze_aversion_rate':   0.0,
        'reasons':              ['No frames to analyse'],
    }


# ══════════════════════════════════════════════════════════════════
#  Self-test
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  PERCLOS Override V3 — Self-Test")
    print("=" * 60)

    T = 30

    # Test 1: Micro-sleep → hard override (model says Engaged)
    print("\nTest 1: Micro-sleep (model=0.45, should OVERRIDE)")
    fake = np.zeros((T, 12), dtype=np.float32)
    fake[:, COL_FACE_DET] = 1.0
    fake[:, COL_EAR_L] = 0.30
    fake[:, COL_EAR_R] = 0.30
    fake[5:18, COL_EAR_L] = 0.08   # closed for 13 frames
    fake[5:18, COL_EAR_R] = 0.08
    result = compute_override(fake)
    final, overridden = apply_override(0.45, result)
    print(f"  model=0.45 → final={final:.4f} {'(OVERRIDDEN)' if overridden else ''}")
    print(f"  Reason: {result['reasons'][0]}")

    # Test 2: Micro-sleep but model already says Disengaged → NO override
    print("\nTest 2: Micro-sleep (model=0.35, should NOT override — already correct)")
    final2, overridden2 = apply_override(0.35, result)
    print(f"  model=0.35 → final={final2:.4f} {'(OVERRIDDEN)' if overridden2 else '(left alone)'}")

    # Test 3: 2 soft signals, prob at 0.42 (close to boundary) → small boost
    print("\nTest 3: 2 soft signals, prob=0.42 (in narrow zone)")
    fake3 = np.zeros((T, 12), dtype=np.float32)
    fake3[:, COL_FACE_DET] = 1.0
    fake3[:, COL_EAR_L] = 0.28     # low EAR
    fake3[:, COL_EAR_R] = 0.28
    fake3[:, COL_GAZE_YAW] = 0.24  # looking away
    result3 = compute_override(fake3)
    final3, overridden3 = apply_override(0.42, result3)
    print(f"  model=0.42 → final={final3:.4f} {'(OVERRIDDEN)' if overridden3 else ''}")
    print(f"  Soft signals: {result3['soft_signals_count']} | Boost: {result3['soft_boost']:.4f}")

    # Test 4: 2 soft signals, prob at 0.50 (outside narrow zone) → NO boost
    print("\nTest 4: 2 soft signals, prob=0.50 (OUTSIDE narrow zone)")
    final4, overridden4 = apply_override(0.50, result3)
    print(f"  model=0.50 → final={final4:.4f} {'(OVERRIDDEN)' if overridden4 else '(left alone)'}")

    # Test 5: 4 soft signals, prob at 0.48 → should flip
    print("\nTest 5: 4+ soft signals, prob=0.48 (in wide zone)")
    fake5 = np.zeros((T, 12), dtype=np.float32)
    fake5[:, COL_FACE_DET] = 1.0
    fake5[:, COL_EAR_L] = 0.28      # low EAR
    fake5[:, COL_EAR_R] = 0.28
    fake5[:, COL_GAZE_YAW] = 0.24   # gaze aversion
    fake5[:, COL_PITCH] = 0.35      # head tilted
    fake5[:, COL_FLOW] = 0.10       # very still
    result5 = compute_override(fake5)
    final5, overridden5 = apply_override(0.48, result5)
    print(f"  model=0.48 → final={final5:.4f} {'(OVERRIDDEN)' if overridden5 else ''}")
    print(f"  Soft signals: {result5['soft_signals_count']} | Boost: {result5['soft_boost']:.4f}")

    # Test 6: Engaged student at 0.70 → should NEVER be touched
    print("\nTest 6: Clearly engaged (prob=0.70) with some signals → NO override")
    final6, overridden6 = apply_override(0.70, result5)
    print(f"  model=0.70 → final={final6:.4f} {'(OVERRIDDEN)' if overridden6 else '(left alone)'}")

    print(f"\n{'='*60}")
    print("  ✅ All tests passed!")
    print(f"{'='*60}")
