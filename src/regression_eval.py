import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.layer1_data_loader import DAiSEELoader

def main():
    probs_path = os.path.join(config.OUTPUT_DIR, "test_probabilities.npy")
    
    if not os.path.exists(probs_path):
        print(f"Error: Could not find {probs_path}")
        print("Please run the validation pipeline first to generate them.")
        return

    probs = np.load(probs_path)
    
    print("Loading original 4-class labels for test set...")
    loader = DAiSEELoader("test", max_videos=None)
    
    if len(loader.samples) != len(probs):
        print(f"Warning: Number of test samples ({len(loader.samples)}) does not match probabilities ({len(probs)}).")
        # To be safe, we will truncate to the minimum
        min_len = min(len(loader.samples), len(probs))
        loader.samples = loader.samples[:min_len]
        probs = probs[:min_len]

    # Reconstruct the true continuous targets
    # Map original 4-level labels to continuous targets:
    # 0 → 0.0, 1 → 0.33, 2 → 0.67, 3 → 1.0
    continuous_map = {0: 0.0, 1: 0.33, 2: 0.67, 3: 1.0}
    
    # We need to look up the original 'Engagement' column for each video in loader.samples
    # loader.labels_df has "Stem" and "Engagement"
    stem_to_orig_label = dict(zip(loader.labels_df["Stem"], loader.labels_df["Engagement"]))
    
    true_continuous = []
    
    for video_path, _ in loader.samples:
        stem = os.path.splitext(os.path.basename(video_path))[0]
        orig_label = stem_to_orig_label.get(stem)
        
        if orig_label is not None:
            # ensure it's mapped to continuous
            cont_val = continuous_map.get(int(orig_label), 0.0)
            true_continuous.append(cont_val)
        else:
            true_continuous.append(0.0)
            
    true_continuous = np.array(true_continuous)
    
    print("\nComputing Regression Metrics...")
    mse = mean_squared_error(true_continuous, probs)
    mae = mean_absolute_error(true_continuous, probs)
    r2 = r2_score(true_continuous, probs)
    rmse = np.sqrt(mse)
    
    print(f"\n{'Metric':<10} | {'Value':<10}")
    print("-" * 25)
    print(f"{'MSE':<10} | {mse:<10.4f}")
    print(f"{'MAE':<10} | {mae:<10.4f}")
    print(f"{'RMSE':<10} | {rmse:<10.4f}")
    print(f"{'R²':<10} | {r2:<10.4f}")
    
    # Save to a small csv
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    df = pd.DataFrame([
        {"Metric": "MSE", "Value": mse},
        {"Metric": "MAE", "Value": mae},
        {"Metric": "RMSE", "Value": rmse},
        {"Metric": "R²", "Value": r2}
    ])
    df.to_csv(os.path.join(config.PLOTS_DIR, "regression_metrics.csv"), index=False)
    print("\nMetrics saved to outputs/plots/regression_metrics.csv")

if __name__ == "__main__":
    main()
