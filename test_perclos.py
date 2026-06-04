"""
test_perclos.py — Before vs After PERCLOS Override Test
========================================================
Runs the model on ALL 85 disengaged test videos, then applies
the PERCLOS deterministic override and shows the improvement.

Usage:
    python test_perclos.py
"""

import os
import sys
import numpy as np
import torch
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config
config.create_output_dirs()

from src.layer4_model import load_model
from src.perclos_override import compute_override, apply_override
from torchvision import transforms
import pandas as pd


def find_disengaged_test_videos():
    """Find all disengaged videos in the test set."""
    df = pd.read_csv(config.LABELS_CSV)
    df.columns = df.columns.str.strip()
    df['ClipID'] = df['ClipID'].str.strip()
    df['label'] = df['Engagement'].apply(lambda x: 0 if x in [0, 1] else 1)
    dis_clips = set(df[df['label'] == 0]['ClipID'].tolist())

    found = []
    for root, dirs, files in os.walk(config.DAISEE_TEST):
        for f in files:
            if f in dis_clips:
                found.append(os.path.join(root, f))
    return found


def find_engaged_test_videos(max_n=100):
    """Find some engaged videos for comparison."""
    df = pd.read_csv(config.LABELS_CSV)
    df.columns = df.columns.str.strip()
    df['ClipID'] = df['ClipID'].str.strip()
    df['label'] = df['Engagement'].apply(lambda x: 0 if x in [0, 1] else 1)
    eng_clips = set(df[df['label'] == 1]['ClipID'].tolist())

    found = []
    for root, dirs, files in os.walk(config.DAISEE_TEST):
        for f in files:
            if f in eng_clips and len(found) < max_n:
                found.append(os.path.join(root, f))
    return found


def run_inference(model, video_path, device, transform_fn):
    """Run model inference on a single video, return (probability, raw_features)."""
    from src.layer2_preprocessing import extract_video_features
    from src.layer3_feature_engineering import engineer_video_features

    # Get raw Layer 2 features (for PERCLOS analysis)
    raw_features = extract_video_features(video_path)

    # Get engineered features
    eng_tensor = engineer_video_features(raw_features)

    # Extract video frames for CNN
    cap = cv2.VideoCapture(video_path)
    T = config.FRAMES_PER_VIDEO
    frames_list = []
    while cap.isOpened() and len(frames_list) < T:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(cv2.resize(frame, config.FRAME_RESIZE), cv2.COLOR_BGR2RGB)
        frames_list.append(transform_fn(rgb))
    cap.release()
    while len(frames_list) < T:
        frames_list.append(torch.zeros(3, *config.FRAME_RESIZE))

    frames_t = torch.stack(frames_list).unsqueeze(0).to(device)
    eng_mean = torch.from_numpy(eng_tensor.mean(axis=0)).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(frames_t, eng_mean)
        prob = torch.sigmoid(logit.squeeze()).item()

    return prob, raw_features


def main():
    print("\n" + "=" * 65)
    print("   PERCLOS OVERRIDE TEST — Before vs After Comparison")
    print("=" * 65)

    # Load model
    model_path = os.path.join(config.MODELS_DIR, "best_model.pt")
    print(f"\n[1] Loading model from {model_path}")
    model = load_model(model_path)
    model.eval()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    print(f"    Device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Find disengaged test videos
    print(f"\n[2] Finding disengaged test videos...")
    dis_videos = find_disengaged_test_videos()
    print(f"    Found {len(dis_videos)} disengaged test videos")

    # Find some engaged videos too
    eng_videos = find_engaged_test_videos(max_n=50)
    print(f"    Found {len(eng_videos)} engaged test videos (sample)")

    # ── Test on DISENGAGED videos ──────────────────────────────
    print(f"\n[3] Running inference on {len(dis_videos)} DISENGAGED videos...")
    print("-" * 65)

    dis_results = []
    for i, vpath in enumerate(dis_videos):
        clip = os.path.basename(vpath)
        try:
            prob, raw_feats = run_inference(model, vpath, device, transform)
            override = compute_override(raw_feats)
            final_prob, was_overridden = apply_override(prob, override)

            before_pred = "Engaged" if prob >= config.DECISION_THRESHOLD else "Disengaged"
            after_pred  = "Engaged" if final_prob >= config.DECISION_THRESHOLD else "Disengaged"

            dis_results.append({
                'clip': clip,
                'model_prob': prob,
                'final_prob': final_prob,
                'before_pred': before_pred,
                'after_pred': after_pred,
                'overridden': was_overridden,
                'perclos': override['perclos'],
                'max_streak': override['max_closed_streak'],
                'face_absent': override['face_absence_rate'],
                'reasons': override['reasons'],
            })

            status = ""
            if was_overridden:
                if before_pred == "Engaged" and after_pred == "Disengaged":
                    status = "🔄 FIXED!"
                elif after_pred == "Disengaged":
                    status = "✅ (already correct)"
            elif after_pred == "Disengaged":
                status = "✅"
            else:
                status = "❌ still missed"

            print(f"  [{i+1:2d}/{len(dis_videos)}] {clip}: "
                  f"model={prob:.4f} → final={final_prob:.4f} | "
                  f"PERCLOS={override['perclos']:.0%} | "
                  f"streak={override['max_closed_streak']} | "
                  f"{status}")

        except Exception as e:
            print(f"  [{i+1:2d}/{len(dis_videos)}] {clip}: ERROR — {e}")

    # ── Test on ENGAGED videos (check false positives) ─────────
    print(f"\n[4] Running inference on {len(eng_videos)} ENGAGED videos (false positive check)...")
    print("-" * 65)

    eng_results = []
    for i, vpath in enumerate(eng_videos):
        clip = os.path.basename(vpath)
        try:
            prob, raw_feats = run_inference(model, vpath, device, transform)
            override = compute_override(raw_feats)
            final_prob, was_overridden = apply_override(prob, override)

            before_pred = "Engaged" if prob >= config.DECISION_THRESHOLD else "Disengaged"
            after_pred  = "Engaged" if final_prob >= config.DECISION_THRESHOLD else "Disengaged"

            eng_results.append({
                'clip': clip,
                'model_prob': prob,
                'final_prob': final_prob,
                'before_pred': before_pred,
                'after_pred': after_pred,
                'overridden': was_overridden,
            })

            if was_overridden and after_pred == "Disengaged" and before_pred == "Engaged":
                print(f"  [{i+1:2d}] {clip}: ⚠️ NEW FALSE ALARM — model={prob:.4f} → final={final_prob:.4f}")

        except Exception as e:
            pass

    # ═══════════════════════════════════════════════════════════
    #  SUMMARY
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 65)
    print("   📊 RESULTS COMPARISON: Before vs After PERCLOS Override")
    print("=" * 65)

    if dis_results:
        # Disengaged metrics
        before_correct_dis = sum(1 for r in dis_results if r['before_pred'] == "Disengaged")
        after_correct_dis  = sum(1 for r in dis_results if r['after_pred'] == "Disengaged")
        total_dis = len(dis_results)
        overridden_count = sum(1 for r in dis_results if r['overridden'])
        fixed_count = sum(1 for r in dis_results
                         if r['overridden'] and r['before_pred'] == "Engaged" and r['after_pred'] == "Disengaged")

        print(f"\n  DISENGAGED Videos ({total_dis} total):")
        print(f"  ┌─────────────────────────────────────────────────────┐")
        print(f"  │  BEFORE override:  {before_correct_dis:3d}/{total_dis} detected ({100*before_correct_dis/total_dis:.1f}% recall)")
        print(f"  │  AFTER  override:  {after_correct_dis:3d}/{total_dis} detected ({100*after_correct_dis/total_dis:.1f}% recall)")
        print(f"  │  ─────────────────────────────────────────────────  │")
        print(f"  │  Improvement:      +{after_correct_dis - before_correct_dis} more caught!")
        print(f"  │  Overrides fired:  {overridden_count}")
        print(f"  │  Fixes:            {fixed_count} (wrong→correct)")
        print(f"  └─────────────────────────────────────────────────────┘")

    if eng_results:
        before_correct_eng = sum(1 for r in eng_results if r['before_pred'] == "Engaged")
        after_correct_eng  = sum(1 for r in eng_results if r['after_pred'] == "Engaged")
        total_eng = len(eng_results)
        new_false_alarms = sum(1 for r in eng_results
                               if r['overridden'] and r['before_pred'] == "Engaged" and r['after_pred'] == "Disengaged")

        print(f"\n  ENGAGED Videos ({total_eng} sampled):")
        print(f"  ┌─────────────────────────────────────────────────────┐")
        print(f"  │  BEFORE override:  {before_correct_eng:3d}/{total_eng} correct ({100*before_correct_eng/total_eng:.1f}%)")
        print(f"  │  AFTER  override:  {after_correct_eng:3d}/{total_eng} correct ({100*after_correct_eng/total_eng:.1f}%)")
        print(f"  │  New false alarms: {new_false_alarms}")
        print(f"  └─────────────────────────────────────────────────────┘")

    # Print override details
    if dis_results:
        overridden_videos = [r for r in dis_results if r['overridden']]
        if overridden_videos:
            print(f"\n  Override Details (Disengaged videos that triggered override):")
            print(f"  {'─'*60}")
            for r in overridden_videos:
                icon = "🔄" if r['before_pred'] == "Engaged" and r['after_pred'] == "Disengaged" else "✅"
                print(f"    {icon} {r['clip']}:")
                print(f"       model={r['model_prob']:.4f} → final={r['final_prob']:.4f}")
                print(f"       PERCLOS={r['perclos']:.0%}, streak={r['max_streak']}, face_absent={r['face_absent']:.0%}")
                for reason in r['reasons']:
                    print(f"       → {reason}")

    print(f"\n{'='*65}")
    print("  ✅ Test complete!")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
