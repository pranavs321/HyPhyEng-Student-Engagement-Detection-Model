"""
run_pipeline.py — Master orchestrator for all six layers.
Usage:
    python src/run_pipeline.py [--smoke-test] [--videos N] [--skip-train]
"""
import os
import sys
import argparse
import random
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

config.create_output_dirs()


def main():
    parser = argparse.ArgumentParser(description="Multimodal Engagement Pipeline")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run on 5 videos only for quick validation")
    parser.add_argument("--videos", type=int, default=None,
                        help="Max videos per split (None = all)")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Skip Layer 2/3 if tensors already saved")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip Layer 4 training, load existing model")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute features even if .npy files exist")
    args = parser.parse_args()

    max_videos = 5 if args.smoke_test else args.videos

    print("\n" + "╔" + "═" * 55 + "╗")
    print("║   Multimodal Student Engagement Detection Pipeline   ║")
    print("╠" + "═" * 55 + "╣")
    print(f"║  DAiSEE root : {config.DAISEE_ROOT[:40]:<40} ║")
    print(f"║  Max videos  : {str(max_videos):<40} ║")
    print(f"║  Smoke test  : {str(args.smoke_test):<40} ║")
    print("╚" + "═" * 55 + "╝\n")

    # ── LAYER 1: Load data ─────────────────────────────────────────
    print("▶ LAYER 1: Input & Data Loading")
    from src.layer1_data_loader import DAiSEELoader
    train_loader = DAiSEELoader("train", max_videos=max_videos)
    val_loader   = DAiSEELoader("val",   max_videos=max_videos)
    test_loader  = DAiSEELoader("test",  max_videos=max_videos)

    train_samples = list(train_loader)
    val_samples   = list(val_loader)
    test_samples  = list(test_loader)

    if not train_samples:
        print("\n❌ No training videos found. Check config.DAISEE_ROOT and re-download DAiSEE.")
        sys.exit(1)

    # ── LAYER 2: Preprocessing ─────────────────────────────────────
    print("\n▶ LAYER 2: Preprocessing (MediaPipe + rPPG + Optical Flow)")
    from src.layer2_preprocessing import preprocess_batch
    train_l2 = preprocess_batch(train_samples, overwrite=args.overwrite)
    val_l2   = preprocess_batch(val_samples,   overwrite=args.overwrite)
    test_l2  = preprocess_batch(test_samples,  overwrite=args.overwrite)

    # ── LAYER 3: Feature Engineering ───────────────────────────────
    print("\n▶ LAYER 3: Feature Engineering (Rolling Stats + Fourier)")
    from src.layer3_feature_engineering import engineer_batch
    # NOTE: oversample=False — WeightedRandomSampler in Layer 4 handles
    # class balancing properly without creating mismatched video/feature pairs
    train_tensors, train_labels = engineer_batch(
        train_l2, oversample=False, overwrite=args.overwrite
    )
    val_tensors,   val_labels   = engineer_batch(
        val_l2,   oversample=False, overwrite=args.overwrite
    )
    test_tensors,  test_labels  = engineer_batch(
        test_l2,  oversample=False, overwrite=args.overwrite
    )

    # No SMA oversampling → no synthetic expansion needed
    train_samples_aug = train_samples

    # ── LAYER 4: Model Training / Loading ─────────────────────────
    print("\n▶ LAYER 4: Fusion & Modeling (EfficientNetB0 + BiLSTM + Focal Loss)")
    from src.layer4_model import train_model, load_model

    model_path = os.path.join(config.MODELS_DIR, "best_model.pt")

    if args.skip_train and os.path.exists(model_path):
        print(f"[Layer 4] Loading existing model from {model_path}")
        model = load_model(model_path)
    else:
        model = train_model(
            train_samples=train_samples_aug,
            eng_tensors_train=train_tensors,
            val_samples=val_samples,
            eng_tensors_val=val_tensors,
            save_path=model_path,
        )

    # ── LAYER 5: Validation & Interpretation (with PERCLOS Override) ───
    print("\n▶ LAYER 5: Validation & Interpretation")
    if config.PERCLOS_OVERRIDE_ENABLED:
        print("  🎯 PERCLOS Deterministic Override: ENABLED")
    from src.layer5_validation import evaluate_model
    metrics = evaluate_model(model, test_samples, test_tensors,
                             raw_l2_paths=test_l2)

    print("\n┌─ Final Summary (after PERCLOS override) ───────────┐")
    for k, v in metrics.items():
        print(f"│  {k:<22}: {v:.4f}")
    print("└────────────────────────────────────────────────────┘")

    print("\n✅ Pipeline complete! Outputs in:", config.OUTPUTS_DIR)
    print("   Start dashboard: cd dashboard && python app.py")


if __name__ == "__main__":
    main()
