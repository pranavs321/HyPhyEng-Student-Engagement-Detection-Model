import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

N_BOOTSTRAPS = 1000

labels = np.load("outputs/test_labels.npy")
probs = np.load("outputs/test_probabilities.npy")

preds = (probs >= 0.5).astype(int)

metrics = {
    "Accuracy": [],
    "Macro_F1": [],
    "MCC": [],
    "ROC_AUC": []
}

for _ in range(N_BOOTSTRAPS):

    idx = np.random.choice(
        len(labels),
        len(labels),
        replace=True
    )

    y_true = labels[idx]
    y_pred = preds[idx]
    y_prob = probs[idx]

    metrics["Accuracy"].append(
        accuracy_score(y_true, y_pred)
    )

    metrics["Macro_F1"].append(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    metrics["MCC"].append(
        matthews_corrcoef(
            y_true,
            y_pred
        )
    )

    try:
        metrics["ROC_AUC"].append(
            roc_auc_score(
                y_true,
                y_prob
            )
        )
    except:
        pass


print("\n95% Confidence Intervals")

for name, values in metrics.items():

    lower = np.percentile(values, 2.5)
    upper = np.percentile(values, 97.5)
    mean = np.mean(values)

    print(
        f"{name}: "
        f"{mean:.4f} "
        f"[{lower:.4f}, {upper:.4f}]"
    )