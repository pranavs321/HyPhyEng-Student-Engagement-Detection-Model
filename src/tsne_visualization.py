import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.layer4_model import load_model, EngagementDataset
from src.layer1_data_loader import DAiSEELoader
from src.layer2_preprocessing import preprocess_batch
from src.layer3_feature_engineering import engineer_batch

def main():
    print("Loading test data for t-SNE visualization...")
    test_loader_daisee = DAiSEELoader("test", max_videos=None)
    test_samples = list(test_loader_daisee)
    
    if not test_samples:
        print("Error: No test samples found. Cannot generate t-SNE plot.")
        return
        
    print("Preprocessing test data...")
    test_l2 = preprocess_batch(test_samples, overwrite=False)
    test_tensors, test_labels = engineer_batch(test_l2, oversample=False, overwrite=False)
    
    videos = [s[0] for s in test_samples]
    
    ds = EngagementDataset(videos, test_tensors, test_labels, load_frames=True, augment=False)
    loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")
    model = load_model()
    model = model.to(device)
    model.eval()
    
    embeddings = []
    labels = []
    probs = []
    
    # Hook to extract embeddings from temporal attention before MLP
    def hook_fn(module, inp, out):
        # out is the attention-weighted sum over T: (B, 512)
        embeddings.append(out.detach().cpu())
        
    hook = model.temporal_attn.register_forward_hook(hook_fn)
    
    print("Running inference to collect embeddings...")
    with torch.no_grad():
        for frames, eng, lbls in loader:
            frames = frames.to(device)
            eng = eng.to(device)
            logits = model(frames, eng)
            p = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
            
            probs.extend(p.tolist())
            labels.extend(lbls.numpy().tolist())
            
    hook.remove()
    
    embeddings = torch.cat(embeddings, dim=0).numpy()
    labels = np.array(labels)
    probs = np.array(probs)
    
    print(f"Collected embeddings shape: {embeddings.shape}")
    
    print("Running t-SNE (this might take a minute)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    coords = tsne.fit_transform(embeddings)
    
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    
    # Plot 1: Colored by True Label
    plt.figure(figsize=(8, 6))
    plt.scatter(coords[labels==1, 0], coords[labels==1, 1], c='blue', alpha=0.3, label='Engaged (1)')
    plt.scatter(coords[labels==0, 0], coords[labels==0, 1], c='red', alpha=0.7, label='Disengaged (0)')
    plt.title("t-SNE of Learned Latent Representations (True Labels)")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    out_path_labels = os.path.join(config.PLOTS_DIR, "tsne_embeddings.png")
    plt.tight_layout()
    plt.savefig(out_path_labels, dpi=300)
    plt.close()
    print(f"Saved t-SNE plot (by label) to {out_path_labels}")
    
    # Plot 2: Colored by Model Confidence
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=probs, cmap='coolwarm_r', alpha=0.6)
    plt.colorbar(scatter, label="Predicted Probability (Engaged)")
    plt.title("t-SNE Colored by Model Confidence")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    out_path_probs = os.path.join(config.PLOTS_DIR, "tsne_embeddings_confidence.png")
    plt.tight_layout()
    plt.savefig(out_path_probs, dpi=300)
    plt.close()
    print(f"Saved t-SNE plot (by confidence) to {out_path_probs}")

if __name__ == "__main__":
    main()
