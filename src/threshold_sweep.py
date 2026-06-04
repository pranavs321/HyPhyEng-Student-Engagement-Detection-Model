import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, matthews_corrcoef

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

def main():
    probs_path = os.path.join(config.OUTPUT_DIR, "test_probabilities.npy")
    labels_path = os.path.join(config.OUTPUT_DIR, "test_labels.npy")
    
    if not os.path.exists(probs_path) or not os.path.exists(labels_path):
        print(f"Error: Could not find test_probabilities.npy or test_labels.npy in {config.OUTPUT_DIR}")
        print("Please run the validation pipeline first to generate them.")
        return

    probs = np.load(probs_path)
    labels = np.load(labels_path)

    # Note: If PERCLOS override was already applied to these probabilities (or if you want to 
    # apply it here), you would do it in this loop. Since apply_override often hardcodes 
    # specific probability values (like 0.10) or subtracts a boost, the threshold will naturally 
    # classify those overridden values appropriately. 
    # For a perfect implementation that re-computes PERCLOS at each threshold, you would 
    # need to load the L2 raw features here. For this sweep, we assume the raw model probabilities.
    
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    results = []
    
    print(f"{'Threshold':<10} | {'Dis. Prec':<10} | {'Dis. Rec':<10} | {'Dis. F1':<10} | {'Eng. F1':<10} | {'Accuracy':<10} | {'MCC':<10}")
    print("-" * 85)
    
    for t in thresholds:
        preds = (probs >= t).astype(int)
        
        # apply PERCLOS override here too if needed (placeholder for logic)
        # In a full implementation, you would load raw features, call compute_override(), 
        # and adjust `preds` accordingly based on the rules.
        
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
        acc = accuracy_score(labels, preds)
        mcc = matthews_corrcoef(labels, preds)
        
        results.append([t, p[0], r[0], f1[0], f1[1], acc, mcc])
        
        print(f"{t:<10.2f} | {p[0]:<10.3f} | {r[0]:<10.3f} | {f1[0]:<10.3f} | {f1[1]:<10.3f} | {acc:<10.3%} | {mcc:<10.3f}")

    df = pd.DataFrame(results, columns=["Threshold", "Dis. Precision", "Dis. Recall", "Dis. F1", "Eng. F1", "Accuracy", "MCC"])
    
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    csv_path = os.path.join(config.PLOTS_DIR, "threshold_sweep.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(df["Threshold"], df["Dis. F1"], marker='o', label="Disengaged F1")
    plt.plot(df["Threshold"], df["Eng. F1"], marker='s', label="Engaged F1")
    plt.plot(df["Threshold"], df["Accuracy"], marker='^', label="Accuracy")
    plt.plot(df["Threshold"], df["MCC"], marker='x', label="MCC")
    
    plt.axvline(x=0.40, color='r', linestyle='--', label='Chosen Threshold (0.40)')
    
    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Decision Threshold Sensitivity Analysis")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plot_path = os.path.join(config.PLOTS_DIR, "threshold_sweep.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    main()
