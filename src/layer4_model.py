"""
layer4_model.py — Layer 4: Fusion & Modeling (V2 — IMPROVED)
=============================================================
Architecture:
  ┌─────────────────────────────────────────────────────┐
  │  Spatial Encoder  (per-frame CNN)                   │
  │    EfficientNetB0 pretrained — 1280-dim embedding   │
  │    (frames resized to 224×224, passed as batch)     │
  │    FROZEN for first 3 epochs, then unfrozen         │
  └───────────────────┬─────────────────────────────────┘
                      │  sequence of (T, 1280) embeddings
  ┌───────────────────▼─────────────────────────────────┐
  │  Temporal Encoder  (BiLSTM + Attention Pooling)     │
  │    2-layer Bidirectional LSTM, hidden=256           │
  │    Attention mechanism pools ALL timesteps → (512,) │
  └───────────────────┬─────────────────────────────────┘
                      │
  ┌───────────────────▼─────────────────────────────────┐
  │  Fusion MLP                                         │
  │    Concat [Attention-out (512) + Layer3-feats (58)] │
  │    → Linear(570, 256) → ReLU → Dropout             │
  │    → Linear(256, 64)  → ReLU → Dropout             │
  │    → Linear(64, 1)    → Sigmoid                    │
  └─────────────────────────────────────────────────────┘

Key improvements over V1:
  1. WeightedRandomSampler — every batch is 50/50 balanced
  2. CNN backbone frozen first, then gradually unfrozen
  3. Attention pooling — uses ALL timesteps instead of only last
  4. Video augmentation — random flip + brightness jitter
  5. Label smoothing in focal loss for better calibration

Loss: Focal Loss (alpha=0.90, gamma=3.0) with label smoothing.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from tqdm import tqdm

try:
    import timm
    TIMM_OK = True
except ImportError:
    TIMM_OK = False
    print("[Layer 4] WARNING: timm not installed — EfficientNet unavailable.")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# ─────────────────────────────────────────────────────────
#  FOCAL LOSS with label smoothing
# ─────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Binary Focal Loss with optional label smoothing.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: float = 0.90, gamma: float = 3.0,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Label smoothing: push 0→0.05, 1→0.95
        smooth_targets = targets.float() * (1 - self.smoothing) + self.smoothing / 2

        probs   = torch.sigmoid(logits.squeeze(1))
        bce     = F.binary_cross_entropy(probs, smooth_targets, reduction="none")
        p_t     = probs * targets.float() + (1 - probs) * (1 - targets.float())
        alpha_t = self.alpha * (1 - targets.float()) + (1 - self.alpha) * targets.float()
        # Note: alpha weights the MINORITY class (0=Disengaged) MORE
        loss    = alpha_t * (1 - p_t) ** self.gamma * bce
        return loss.mean()


# ─────────────────────────────────────────────────────────
#  DATASET with augmentation
# ─────────────────────────────────────────────────────────

class EngagementDataset(Dataset):
    """
    Yields (frames_tensor, eng_features_tensor, label) for each video.

    frames_tensor:    (T, 3, 224, 224) — raw video frames for CNN
    eng_features:     (58,) — mean of Layer-3 engineered features (collapsed for MLP branch)
    label:            scalar int 0 or 1
    """

    def __init__(self, video_paths: list, eng_tensors: list, labels: list,
                 load_frames: bool = True, augment: bool = False):
        assert len(eng_tensors) == len(labels)
        self.video_paths = video_paths
        self.eng_tensors = eng_tensors
        self.labels      = labels
        self.load_frames = load_frames
        self.augment     = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        import cv2
        from torchvision import transforms

        label    = torch.tensor(self.labels[idx], dtype=torch.long)
        eng_feat = torch.from_numpy(self.eng_tensors[idx].mean(axis=0))  # (58,)

        if self.load_frames and self.video_paths and self.video_paths[idx]:
            cap      = cv2.VideoCapture(self.video_paths[idx])
            total_f  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            T        = config.FRAMES_PER_VIDEO
            indices  = set(np.linspace(0, max(total_f - 1, 0), T, dtype=int))

            # Build transform — with augmentation for training
            if self.augment:
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(15),
                    transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.1),
                    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
                    transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225]),
                ])
            else:
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225]),
                ])

            frames_list = []
            fi = 0
            while cap.isOpened() and len(frames_list) < T:
                ret, frame = cap.read()
                if not ret:
                    break
                if fi in indices:
                    frame_rgb = cv2.cvtColor(
                        cv2.resize(frame, config.FRAME_RESIZE), cv2.COLOR_BGR2RGB
                    )
                    frames_list.append(transform(frame_rgb))
                fi += 1
            cap.release()

            while len(frames_list) < T:
                frames_list.append(torch.zeros(3, *config.FRAME_RESIZE))
            frames_tensor = torch.stack(frames_list[:T])
        else:
            T = config.FRAMES_PER_VIDEO
            frames_tensor = torch.zeros(T, 3, *config.FRAME_RESIZE)

        return frames_tensor, eng_feat, label


# ─────────────────────────────────────────────────────────
#  TEMPORAL ATTENTION POOLING
# ─────────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """
    Learnable attention over LSTM timesteps.
    Instead of just taking the last hidden state, this learns which
    frames are most important for classification.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lstm_out: (B, T, hidden_dim)
        Returns:
            context: (B, hidden_dim)  — attention-weighted sum over T
        """
        scores = self.attn(lstm_out).squeeze(-1)           # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(2)  # (B, T, 1)
        context = (lstm_out * weights).sum(dim=1)           # (B, hidden_dim)
        return context


# ─────────────────────────────────────────────────────────
#  MODEL (V2 — with attention pooling)
# ─────────────────────────────────────────────────────────

class EngagementModel(nn.Module):
    """
    EfficientNetB0 (spatial) + BiLSTM (temporal) + Attention + MLP fusion.
    """

    def __init__(self, eng_feat_dim: int = 58):
        super().__init__()
        self.eng_feat_dim = eng_feat_dim

        # ── Spatial encoder (EfficientNetB0, pretrained ImageNet) ──
        if TIMM_OK:
            self.cnn = timm.create_model(
                config.EFFICIENTNET_MODEL,
                pretrained=True,
                num_classes=0,
                global_pool="avg",
            )
            spatial_dim = self.cnn.num_features
        else:
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            )
            spatial_dim = 64

        self.spatial_dim = spatial_dim

        # ── Temporal encoder (BiLSTM) ───────────────────────────────
        self.lstm = nn.LSTM(
            input_size=spatial_dim,
            hidden_size=config.LSTM_HIDDEN,
            num_layers=config.LSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=config.DROPOUT if config.LSTM_LAYERS > 1 else 0.0,
        )
        lstm_out_dim = config.LSTM_HIDDEN * 2   # bidirectional

        # ── Temporal Attention ──────────────────────────────────────
        self.temporal_attn = TemporalAttention(lstm_out_dim)

        # ── Fusion MLP ───────────────────────────────────────────────
        fused_dim = lstm_out_dim + eng_feat_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(64, 1),   # binary logit
        )

    def forward(self, frames: torch.Tensor, eng_feat: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape

        # Run CNN on all frames in parallel → (B*T, spatial_dim)
        frames_flat  = frames.view(B * T, C, H, W)
        spatial_out  = self.cnn(frames_flat)
        spatial_seq  = spatial_out.view(B, T, -1)

        # BiLSTM over time
        lstm_out, _  = self.lstm(spatial_seq)       # (B, T, lstm_out_dim)

        # Attention-weighted pooling over ALL timesteps (instead of just last)
        temporal_feat = self.temporal_attn(lstm_out)  # (B, lstm_out_dim)

        # Fuse with Layer-3 engineered features
        fused  = torch.cat([temporal_feat, eng_feat], dim=1)
        logits = self.fusion(fused)
        return logits


# ─────────────────────────────────────────────────────────
#  TRAINING LOOP (V2 — with balanced sampling + freeze/unfreeze)
# ─────────────────────────────────────────────────────────

def _freeze_cnn(model):
    """Freeze the CNN backbone to prevent destroying pretrained features."""
    for param in model.cnn.parameters():
        param.requires_grad = False
    print("[Layer 4] 🧊 CNN backbone FROZEN (only LSTM+MLP trains)")

def _unfreeze_cnn(model):
    """Unfreeze the CNN backbone for fine-tuning."""
    for param in model.cnn.parameters():
        param.requires_grad = True
    print("[Layer 4] 🔥 CNN backbone UNFROZEN (full fine-tuning)")


def train_model(train_samples: list, eng_tensors_train: list,
                val_samples: list,   eng_tensors_val: list,
                save_path: str = None) -> EngagementModel:
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"\n[Layer 4] Training on device: {device}")

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(config.MODELS_DIR, "best_model.pt")

    # ── Datasets ──────────────────────────────────────────────────
    train_videos = [s[0] for s in train_samples]
    train_labels = [s[1] for s in train_samples]
    val_videos   = [s[0] for s in val_samples]
    val_labels   = [s[1] for s in val_samples]

    train_ds = EngagementDataset(train_videos, eng_tensors_train, train_labels,
                                 load_frames=True, augment=True)
    val_ds   = EngagementDataset(val_videos,   eng_tensors_val,   val_labels,
                                 load_frames=True, augment=False)

    # ── IMPROVEMENT #1: WeightedRandomSampler ─────────────────────
    # Every batch will be roughly 50/50 Disengaged/Engaged
    class_counts = np.bincount(train_labels, minlength=2)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_labels),
        replacement=True
    )

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              sampler=sampler, num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)

    # ── Model, Loss, Optimiser ─────────────────────────────────────
    model = EngagementModel().to(device)

    # NOTE: No auto-resume from old checkpoint — always start fresh
    # to avoid inheriting collapsed weights from previous failed runs.

    criterion = FocalLoss(alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA)

    # ── CNN stays FROZEN throughout — pretrained features are good enough ──
    # With only 248 minority videos, unfreezing causes catastrophic forgetting
    _freeze_cnn(model)

    # Only optimise unfrozen parameters (LSTM + Attention + MLP)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.MAX_EPOCHS, eta_min=1e-6
    )

    best_val_f1 = 0.0
    patience_cnt = 0

    for epoch in range(1, config.MAX_EPOCHS + 1):
        # ── Training ─────────────────────────────────────────────
        model.train()
        # Keep CNN in eval mode even during training (frozen + batch norm uses running stats)
        model.cnn.eval()

        train_loss = 0.0
        n_batches = 0
        for frames, eng, labels in tqdm(train_loader,
                                        desc=f"Epoch {epoch:02d} [train]",
                                        leave=False):
            frames = frames.to(device)
            eng    = eng.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(frames, eng)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)
        scheduler.step()

        # ── Validation ───────────────────────────────────────────
        val_f1, val_acc, val_dis_f1 = _evaluate(model, val_loader, device)

        print(f"  Epoch {epoch:02d} [🧊 frozen] | Loss={train_loss:.4f} | "
              f"Val Acc={val_acc:.4f} | Val F1={val_f1:.4f} | Dis F1={val_dis_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved (Macro F1={best_val_f1:.4f}) → {save_path}")
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= config.PATIENCE:
                print(f"  [Early stopping] No improvement for {config.PATIENCE} epochs.")
                break

    print(f"\n[Layer 4] Training complete. Best Val Macro F1 = {best_val_f1:.4f}")
    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
    return model


def _evaluate(model, loader, device) -> tuple:
    """Returns (macro_f1, accuracy, disengaged_f1) on a DataLoader."""
    from sklearn.metrics import f1_score, accuracy_score
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for frames, eng, labels in loader:
            frames = frames.to(device)
            eng    = eng.to(device)
            logits = model(frames, eng)
            probs  = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
            preds  = (probs >= config.DECISION_THRESHOLD).astype(int)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc      = accuracy_score(all_labels, all_preds)
    dis_f1   = f1_score(all_labels, all_preds, pos_label=0, zero_division=0)
    return float(macro_f1), float(acc), float(dis_f1)


def load_model(weights_path: str = None) -> EngagementModel:
    """Load a trained model from disk."""
    if weights_path is None:
        weights_path = os.path.join(config.MODELS_DIR, "best_model.pt")
    model = EngagementModel()
    model.load_state_dict(
        torch.load(weights_path,
                   map_location=torch.device("cpu"))
    )
    model.eval()
    return model
