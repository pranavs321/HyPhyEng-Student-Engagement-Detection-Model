"""
layer5_validation.py — Layer 5: Validation & Interpretation (V2 — with PERCLOS Override)
=========================================================================================
Comprehensive evaluation with integrated PERCLOS deterministic override:
  - Runs model inference → gets raw probabilities
  - Applies PERCLOS physiological override (hard + soft rules)
  - Reports BEFORE vs AFTER metrics side-by-side
  - Confusion matrix, ROC, PR curves (all post-override)
  - Per-class recall check + override statistics
  - Gradient-based saliency for explainability
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless / server safe

from pathlib import Path

try:
    from sklearn.metrics import (
        confusion_matrix, classification_report,
        f1_score, accuracy_score, roc_auc_score,
        matthews_corrcoef, cohen_kappa_score,
        precision_recall_curve, roc_curve,
    )
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    print("[Layer 5] WARNING: scikit-learn not installed — metrics unavailable.")

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Import PERCLOS override
from perclos_override import compute_override, apply_override


# ══════════════════════════════════════════════════════════════════
#  Full Evaluation Suite (V2 — with PERCLOS Override)
# ══════════════════════════════════════════════════════════════════

def evaluate_model(model, test_samples: list, eng_tensors: list,
                   raw_l2_paths: list = None,
                   threshold: float = None) -> dict:
    """
    Run full Layer-5 validation on the test set WITH PERCLOS override.

    Args:
        model:         trained EngagementModel
        test_samples:  list of (video_path, true_label)
        eng_tensors:   aligned Layer-3 engineered tensors
        raw_l2_paths:  list of (raw_npy_path, label) from Layer 2
                       If provided, PERCLOS override is applied
        threshold:     decision threshold (default: config.DECISION_THRESHOLD)

    Returns:
        dict of metric_name → value (all key metrics, post-override)
    """
    from torch.utils.data import DataLoader
    from layer4_model import EngagementDataset

    if threshold is None:
        threshold = config.DECISION_THRESHOLD

    device = torch.device(
        "mps"  if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    model = model.to(device).eval()

    videos = [s[0] for s in test_samples]
    labels = [s[1] for s in test_samples]

    ds     = EngagementDataset(videos, eng_tensors, labels, load_frames=True)
    loader = DataLoader(ds, batch_size=config.BATCH_SIZE,
                        shuffle=False, num_workers=0)

    all_probs  = []
    all_labels = []

    with torch.no_grad():
        for frames, eng, lbls in loader:
            frames = frames.to(device)
            eng    = eng.to(device)
            logits = model(frames, eng)
            probs  = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(lbls.numpy().tolist())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Save raw probabilities for later analysis
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(config.OUTPUT_DIR, "test_probabilities.npy"), all_probs)
    np.save(os.path.join(config.OUTPUT_DIR, "test_labels.npy"), all_labels)

    # ── BEFORE override (raw model predictions) ──────────────────
    before_preds = (all_probs >= threshold).astype(int)
    before_metrics = _compute_metrics(all_labels, before_preds, all_probs)

    # ── PERCLOS Override ─────────────────────────────────────────
    override_enabled = config.PERCLOS_OVERRIDE_ENABLED and raw_l2_paths is not None
    all_probs_after = all_probs.copy()
    override_stats = {
        'total_overridden': 0,
        'hard_overrides': 0,
        'soft_overrides': 0,
        'fixes': 0,           # wrong → correct
        'false_alarms': 0,    # correct → wrong (we want this to be 0)
        'details': [],        # per-video override info
    }

    if override_enabled:
        print("\n[Layer 5] 🎯 PERCLOS Override ENABLED — applying physiological rules...")

        # Build a lookup from video stem → raw .npy path
        raw_path_lookup = {}
        for raw_path, _ in raw_l2_paths:
            stem = os.path.splitext(os.path.basename(raw_path))[0]
            raw_path_lookup[stem] = raw_path

        for i, (video_path, true_label) in enumerate(test_samples):
            if i >= len(all_probs):
                break

            video_stem = os.path.splitext(os.path.basename(video_path))[0]
            raw_npy = raw_path_lookup.get(video_stem)

            if raw_npy is None or not os.path.exists(raw_npy):
                continue

            # Load raw Layer-2 features and compute override
            try:
                raw_features = np.load(raw_npy)
                override_result = compute_override(raw_features)
                final_prob, was_overridden = apply_override(all_probs[i], override_result)

                if was_overridden:
                    old_pred = int(all_probs[i] >= threshold)
                    new_pred = int(final_prob >= threshold)

                    all_probs_after[i] = final_prob
                    override_stats['total_overridden'] += 1

                    if override_result['should_hard_override']:
                        override_stats['hard_overrides'] += 1
                    else:
                        override_stats['soft_overrides'] += 1

                    # Track fixes vs false alarms
                    if old_pred != true_label and new_pred == true_label:
                        override_stats['fixes'] += 1
                    elif old_pred == true_label and new_pred != true_label:
                        override_stats['false_alarms'] += 1

                    override_stats['details'].append({
                        'video': video_stem,
                        'true_label': true_label,
                        'model_prob': float(all_probs[i]),
                        'final_prob': float(final_prob),
                        'old_pred': old_pred,
                        'new_pred': new_pred,
                        'reasons': override_result['reasons'],
                        'perclos': override_result['perclos'],
                        'ear_mean': override_result['ear_mean'],
                        'soft_signals': override_result['soft_signals_count'],
                    })
            except Exception as e:
                pass  # Skip videos with loading errors

    else:
        if not config.PERCLOS_OVERRIDE_ENABLED:
            print("\n[Layer 5] ⏸️  PERCLOS Override DISABLED (config.PERCLOS_OVERRIDE_ENABLED = False)")
        elif raw_l2_paths is None:
            print("\n[Layer 5] ⚠️  PERCLOS Override skipped — raw Layer-2 paths not provided")

    # ── AFTER override predictions ───────────────────────────────
    after_preds = (all_probs_after >= threshold).astype(int)
    after_metrics = _compute_metrics(all_labels, after_preds, all_probs_after)

    # ── Print comprehensive report ───────────────────────────────
    _print_comparison_report(before_metrics, after_metrics, all_labels,
                             before_preds, after_preds, override_stats,
                             override_enabled)
    _plot_confusion_matrix(all_labels, after_preds)
    _plot_roc_pr(all_labels, all_probs_after)
    _calibrate_threshold(all_labels, all_probs)

    # ── Plot before vs after confusion matrices side by side ─────
    if override_enabled and override_stats['total_overridden'] > 0:
        _plot_before_after_cm(all_labels, before_preds, after_preds)

    return after_metrics


def _compute_metrics(y_true, y_pred, y_prob) -> dict:
    if not SKLEARN_OK:
        return {}
    metrics = {
        "accuracy"     : float(accuracy_score(y_true, y_pred)),
        "macro_f1"     : float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "disengaged_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "engaged_f1"   : float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "mcc"          : float(matthews_corrcoef(y_true, y_pred)),
        "kappa"        : float(cohen_kappa_score(y_true, y_pred)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        metrics["roc_auc"] = 0.0

    # Add per-class recall
    dis_mask = (y_true == 0)
    eng_mask = (y_true == 1)
    if dis_mask.sum() > 0:
        metrics["disengaged_recall"] = float((y_pred[dis_mask] == 0).sum() / dis_mask.sum())
    else:
        metrics["disengaged_recall"] = 0.0
    if eng_mask.sum() > 0:
        metrics["engaged_recall"] = float((y_pred[eng_mask] == 1).sum() / eng_mask.sum())
    else:
        metrics["engaged_recall"] = 0.0

    return metrics


def _print_comparison_report(before: dict, after: dict, y_true, y_pred_before,
                              y_pred_after, override_stats: dict, override_enabled: bool):
    print("\n" + "=" * 65)
    print("  LAYER 5 — VALIDATION & INTERPRETATION REPORT")
    if override_enabled:
        print("  (WITH PERCLOS DETERMINISTIC OVERRIDE)")
    print("=" * 65)

    if override_enabled and override_stats['total_overridden'] > 0:
        # Side-by-side comparison
        print(f"\n  {'Metric':<22} {'BEFORE':>10} {'AFTER':>10} {'CHANGE':>10}")
        print(f"  {'─'*22} {'─'*10} {'─'*10} {'─'*10}")

        for key in ["accuracy", "macro_f1", "disengaged_f1", "engaged_f1",
                     "disengaged_recall", "engaged_recall", "mcc", "kappa", "roc_auc"]:
            bval = before.get(key, 0)
            aval = after.get(key, 0)
            diff = aval - bval
            sign = "+" if diff >= 0 else ""
            arrow = "↑" if diff > 0.001 else ("↓" if diff < -0.001 else "→")
            print(f"  {key:<22} {bval:>10.4f} {aval:>10.4f} {sign}{diff:>8.4f} {arrow}")

        # Override statistics
        print(f"\n  ┌── Override Statistics ────────────────────────────────┐")
        print(f"  │  Total overridden:   {override_stats['total_overridden']:>4d} videos                     │")
        print(f"  │  Hard overrides:     {override_stats['hard_overrides']:>4d} (PERCLOS/micro-sleep/face)  │")
        print(f"  │  Soft overrides:     {override_stats['soft_overrides']:>4d} (combo signal boosts)       │")
        print(f"  │  Fixes (wrong→right):{override_stats['fixes']:>4d} ✅                          │")
        print(f"  │  False alarms:       {override_stats['false_alarms']:>4d} ⚠️                           │")
        print(f"  └─────────────────────────────────────────────────────┘")

        # Per-class breakdown
        dis_total = int((y_true == 0).sum())
        eng_total = int((y_true == 1).sum())
        dis_before = int((y_pred_before[y_true == 0] == 0).sum())
        dis_after  = int((y_pred_after[y_true == 0] == 0).sum())
        eng_before = int((y_pred_before[y_true == 1] == 1).sum())
        eng_after  = int((y_pred_after[y_true == 1] == 1).sum())

        print(f"\n  Disengaged detection: {dis_before}/{dis_total} → {dis_after}/{dis_total} "
              f"({100*dis_before/max(dis_total,1):.1f}% → {100*dis_after/max(dis_total,1):.1f}% recall)")
        print(f"  Engaged   detection: {eng_before}/{eng_total} → {eng_after}/{eng_total} "
              f"({100*eng_before/max(eng_total,1):.1f}% → {100*eng_after/max(eng_total,1):.1f}% recall)")

        # Show override details (max 20)
        details = override_stats['details']
        if details:
            print(f"\n  Override Details (showing {min(len(details), 20)} of {len(details)}):")
            print(f"  {'─'*60}")
            for d in details[:20]:
                true_name = config.CLASS_NAMES[d['true_label']]
                old_name  = config.CLASS_NAMES[d['old_pred']]
                new_name  = config.CLASS_NAMES[d['new_pred']]
                icon = "🔄" if d['old_pred'] != d['true_label'] and d['new_pred'] == d['true_label'] else \
                       "⚠️" if d['old_pred'] == d['true_label'] and d['new_pred'] != d['true_label'] else "✅"
                print(f"    {icon} {d['video']}: "
                      f"prob {d['model_prob']:.4f}→{d['final_prob']:.4f} | "
                      f"pred {old_name}→{new_name} | true={true_name} | "
                      f"PERCLOS={d['perclos']:.0%} soft={d['soft_signals']}")
    else:
        # No override — standard report
        m = after
        print(f"  Accuracy     : {m.get('accuracy', 0):.4f}")
        print(f"  Macro F1     : {m.get('macro_f1', 0):.4f}")
        print(f"  MCC          : {m.get('mcc', 0):.4f}")
        print(f"  Cohen Kappa  : {m.get('kappa', 0):.4f}")
        print(f"  ROC-AUC      : {m.get('roc_auc', 0):.4f}")
        print(f"\n  Per-class F1:")
        print(f"    Disengaged : {m.get('disengaged_f1', 0):.4f}")
        print(f"    Engaged    : {m.get('engaged_f1', 0):.4f}")
        print(f"\n  Per-class Recall:")
        print(f"    Disengaged : {m.get('disengaged_recall', 0):.4f}")
        print(f"    Engaged    : {m.get('engaged_recall', 0):.4f}")

    # Critical minority-class check
    dis_recall = after.get('disengaged_recall', 0)
    if dis_recall == 0.0:
        print("\n  ⚠️  CRITICAL: Disengaged recall = 0 — model is ignoring minority class!")
        print("      → Check PERCLOS override or increase FOCAL_ALPHA.")
    elif dis_recall < 0.30:
        print(f"\n  ⚠️  Disengaged recall = {dis_recall:.1%} — still low, consider tuning thresholds.")
    else:
        print(f"\n  ✅  Disengaged recall = {dis_recall:.1%}")

    if SKLEARN_OK:
        unique_lbls = sorted(set(np.unique(y_true).tolist() + np.unique(y_pred_after).tolist()))
        used_names  = [config.CLASS_NAMES[i] for i in unique_lbls if i < len(config.CLASS_NAMES)]
        try:
            print("\n" + classification_report(y_true, y_pred_after,
                                               labels=unique_lbls,
                                               target_names=used_names,
                                               zero_division=0))
        except Exception as e:
            print(f"  (classification_report skipped: {e})")
    print("=" * 65)


def _plot_confusion_matrix(y_true, y_pred):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    labels = sorted(set(np.unique(y_true).tolist() + np.unique(y_pred).tolist()))
    if len(labels) < 2:
        print(f"[Layer 5] Confusion matrix skipped — only 1 class in data (smoke-test mode)")
        return
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n  = len(labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    tick_labels = [config.CLASS_NAMES[i] if i < len(config.CLASS_NAMES) else str(i) for i in labels]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(tick_labels); ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (with PERCLOS Override)")
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    out = os.path.join(config.PLOTS_DIR, "confusion_matrix.png")
    plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()
    print(f"[Layer 5] Confusion matrix → {out}")


def _plot_before_after_cm(y_true, y_pred_before, y_pred_after):
    """Plot before/after confusion matrices side by side."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    labels = sorted(set(np.unique(y_true).tolist()))
    if len(labels) < 2:
        return

    cm_before = confusion_matrix(y_true, y_pred_before, labels=labels)
    cm_after  = confusion_matrix(y_true, y_pred_after,  labels=labels)
    n = len(labels)
    tick_labels = [config.CLASS_NAMES[i] if i < len(config.CLASS_NAMES) else str(i) for i in labels]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, cm, title in [(axes[0], cm_before, "BEFORE Override"),
                           (axes[1], cm_after,  "AFTER Override")]:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(tick_labels); ax.set_yticklabels(tick_labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title)
        thresh = cm.max() / 2.0
        for i in range(n):
            for j in range(n):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")

    out = os.path.join(config.PLOTS_DIR, "confusion_matrix_before_after.png")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(f"[Layer 5] Before/After confusion matrices → {out}")


def _plot_roc_pr(y_true, y_prob):
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    if len(set(y_true.tolist())) < 2:
        print("[Layer 5] ROC/PR curves skipped — only 1 class in data (smoke-test mode)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, label=f"AUC={auc_val:.3f}", color="steelblue", lw=2)
    axes[0].plot([0,1],[0,1],"k--"); axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend()

    # PR (for minority — Disengaged = 0, so invert probs)
    prec, rec, _ = precision_recall_curve(y_true, 1 - y_prob, pos_label=0)
    axes[1].plot(rec, prec, color="tomato", lw=2)
    axes[1].set_title("Precision-Recall (Disengaged class)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")

    out = os.path.join(config.PLOTS_DIR, "roc_pr_curves.png")
    plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()
    print(f"[Layer 5] ROC/PR curves → {out}")


def _calibrate_threshold(y_true, y_prob):
    """Find the probability threshold that maximises F1 for Disengaged class."""
    prec, rec, threshs = precision_recall_curve(y_true, 1 - y_prob, pos_label=0)
    # Harmonic mean (F1)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = int(np.argmax(f1s))
    best_thr = 1 - threshs[min(best_idx, len(threshs) - 1)]
    best_f1  = f1s[best_idx]
    print(f"\n[Layer 5] Optimal Disengaged threshold: {best_thr:.3f} "
          f"(F1={best_f1:.4f})  — current config: {config.DECISION_THRESHOLD}")
    print(f"          → Update config.DECISION_THRESHOLD = {best_thr:.3f} to improve minority recall")


# ══════════════════════════════════════════════════════════════════
#  Frame-level saliency (gradient-based explainability)
# ══════════════════════════════════════════════════════════════════

def compute_frame_saliency(model, video_path: str, eng_tensor: np.ndarray) -> np.ndarray:
    """
    Compute gradient-based frame importance (simplified Grad-CAM proxy).
    Returns (T,) array of importance scores per frame.
    """
    import cv2
    from torchvision import transforms

    device = torch.device("cpu")
    model  = model.to(device).eval()

    T         = config.FRAMES_PER_VIDEO
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    cap    = cv2.VideoCapture(video_path)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs   = set(np.linspace(0, max(total-1,0), T, dtype=int))
    frames_list, fi = [], 0

    while cap.isOpened() and len(frames_list) < T:
        ret, frame = cap.read()
        if not ret: break
        if fi in idxs:
            rgb = cv2.cvtColor(cv2.resize(frame, config.FRAME_RESIZE), cv2.COLOR_BGR2RGB)
            frames_list.append(transform(rgb))
        fi += 1
    cap.release()

    while len(frames_list) < T:
        frames_list.append(torch.zeros(3, *config.FRAME_RESIZE))
    frames_t = torch.stack(frames_list[:T]).unsqueeze(0).requires_grad_(True)
    eng_t    = torch.from_numpy(eng_tensor.mean(axis=0)).unsqueeze(0)

    logit = model(frames_t, eng_t)
    logit.backward()

    grads     = frames_t.grad.squeeze(0)          # (T, 3, H, W)
    saliency  = grads.abs().mean(dim=(1,2,3))     # (T,)
    saliency  = saliency.detach().numpy()
    saliency  = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    return saliency


def plot_saliency_timeline(saliency: np.ndarray, label: int,
                           out_path: str = None):
    """Plot frame-level engagement saliency over time."""
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    T   = len(saliency)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(range(T), saliency, alpha=0.4, color="tomato")
    ax.plot(saliency, color="tomato", lw=1.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Frame index"); ax.set_ylabel("Gradient saliency")
    ax.set_title(f"Frame Importance — True label: {config.CLASS_NAMES[label]}")
    ax.axhline(0.5, linestyle="--", color="gray", alpha=0.6, label="Attention threshold")
    ax.legend()
    if out_path is None:
        out_path = os.path.join(config.PLOTS_DIR, "saliency_timeline.png")
    plt.tight_layout(); plt.savefig(out_path, dpi=120); plt.close()
    print(f"[Layer 5] Saliency timeline → {out_path}")


if __name__ == "__main__":
    print("[Layer 5] Run from run_pipeline.py to get a trained model first.")
