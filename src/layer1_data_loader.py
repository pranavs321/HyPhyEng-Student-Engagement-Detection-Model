"""
layer1_data_loader.py — Layer 1: Input & Data Loader
=====================================================
Walks the DAiSEE dataset, reads labels, applies binary mapping,
and returns a list of (video_path, binary_label) pairs.

Binary Mapping:
  DAiSEE engagement 0 (Very Low)  → 0 (Disengaged)
  DAiSEE engagement 1 (Low)       → 0 (Disengaged)
  DAiSEE engagement 2 (High)      → 1 (Engaged)
  DAiSEE engagement 3 (Very High) → 1 (Engaged)
"""

import os
import sys
import pandas as pd
from collections import Counter
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


class DAiSEELoader:
    """
    Pseudo-multimodal Input Layer for DAiSEE.

    Responsibilities:
    - Parse the AllLabels.csv ground-truth file
    - Walk Train / Validation / Test directories
    - Apply binary engagement label mapping
    - Return structured splits ready for preprocessing
    """

    def __init__(self, split: str = "train", max_videos: int = None):
        """
        Args:
            split: one of 'train', 'val', 'test'
            max_videos: if set, limits total videos loaded (useful for smoke tests)
        """
        self.split = split.lower()
        self.max_videos = max_videos

        self.split_dir = {
            "train": config.DAISEE_TRAIN,
            "val":   config.DAISEE_VAL,
            "test":  config.DAISEE_TEST,
        }[self.split]

        print(f"[Layer 1] Loading DAiSEE — split: {split.upper()}")
        print(f"          Dataset dir : {config.DAISEE_ROOT}")
        print(f"          Labels file : {config.LABELS_CSV}")

        # Load labels
        self.labels_df = self._load_labels()

        # Discover video files
        self.samples = self._build_sample_list()

    # ──────────────────────────────────────────
    #  Private helpers
    # ──────────────────────────────────────────

    def _load_labels(self) -> pd.DataFrame:
        """Parse AllLabels.csv and apply binary mapping to engagement column."""
        if not os.path.exists(config.LABELS_CSV):
            raise FileNotFoundError(
                f"Labels file not found: {config.LABELS_CSV}\n"
                "Make sure DAiSEE is downloaded and DAISEE_ROOT in config.py is correct."
            )

        df = pd.read_csv(config.LABELS_CSV)
        df.columns = df.columns.str.strip()

        # DAiSEE label columns: ClipID, Boredom, Engagement, Confusion, Frustration
        # Normalize column names defensively
        col_map = {}
        for col in df.columns:
            lc = col.lower().strip()
            if "clipid" in lc or "clip_id" in lc or "videoid" in lc:
                col_map[col] = "ClipID"
            elif "engage" in lc:
                col_map[col] = "Engagement"
            elif "boredom" in lc or "bore" in lc:
                col_map[col] = "Boredom"
            elif "confus" in lc:
                col_map[col] = "Confusion"
            elif "frustrat" in lc:
                col_map[col] = "Frustration"
        df = df.rename(columns=col_map)

        # Apply binary mapping to engagement
        df["BinaryLabel"] = df["Engagement"].map(config.BINARY_MAP)

        # Extract video stem (the clip ID without extension)
        df["Stem"] = df["ClipID"].apply(
            lambda x: os.path.splitext(str(x).strip())[0]
        )

        print(f"[Layer 1] Labels loaded — {len(df)} total clips in CSV")
        return df

    def _build_sample_list(self) -> list:
        """Walk the split directory and match videos to their labels."""
        samples = []
        not_found = 0

        # Build lookup: stem → binary label
        stem_to_label = dict(zip(self.labels_df["Stem"], self.labels_df["BinaryLabel"]))

        for root, _, files in os.walk(self.split_dir):
            for file in sorted(files):
                ext = os.path.splitext(file)[1].lower()
                if ext not in config.VIDEO_EXTS:
                    continue

                stem = os.path.splitext(file)[0]
                video_path = os.path.join(root, file)

                if stem in stem_to_label:
                    label = stem_to_label[stem]
                    if label is not None:
                        samples.append((video_path, int(label)))
                else:
                    not_found += 1

                if self.max_videos and len(samples) >= self.max_videos:
                    break
            if self.max_videos and len(samples) >= self.max_videos:
                break

        if not_found:
            print(f"[Layer 1] WARNING: {not_found} video files had no matching label (skipped)")

        # Class distribution report
        label_counts = Counter(lbl for _, lbl in samples)
        total = len(samples)
        print(f"\n[Layer 1] Split '{self.split}' — {total} videos matched with labels")
        print(f"          Class distribution (BEFORE any oversampling):")
        for cls_id, cls_name in enumerate(config.CLASS_NAMES):
            count = label_counts.get(cls_id, 0)
            pct   = 100.0 * count / total if total else 0
            bar   = "█" * int(pct / 2)
            print(f"            {cls_id} ({cls_name:>12s}): {count:5d} | {pct:5.1f}% {bar}")

        imbalance_ratio = (
            label_counts.get(1, 1) / max(label_counts.get(0, 1), 1)
        )
        print(f"          Engaged:Disengaged ratio = {imbalance_ratio:.1f}:1")
        if imbalance_ratio > 3:
            print(f"          [Layer 1] ⚠️  High imbalance detected — Focal Loss will compensate.")

        return samples

    # ──────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def get_class_weights(self) -> list:
        """
        Compute inverse-frequency class weights for use with Focal Loss.
        Returns [weight_disengaged, weight_engaged] as floats.
        """
        counts = Counter(lbl for _, lbl in self.samples)
        total  = sum(counts.values())
        weights = [
            total / (len(config.CLASS_NAMES) * counts.get(i, 1))
            for i in range(len(config.CLASS_NAMES))
        ]
        print(f"[Layer 1] Class weights: "
              f"Disengaged={weights[0]:.2f}, Engaged={weights[1]:.2f}")
        return weights


def load_all_splits(max_videos_per_split: int = None) -> dict:
    """Convenience function — loads train / val / test in one call."""
    return {
        "train": DAiSEELoader("train", max_videos=max_videos_per_split),
        "val":   DAiSEELoader("val",   max_videos=max_videos_per_split),
        "test":  DAiSEELoader("test",  max_videos=max_videos_per_split),
    }


if __name__ == "__main__":
    config.create_output_dirs()
    loader = DAiSEELoader(split="train", max_videos=20)
    print(f"\nSample entries:")
    for path, label in list(loader)[:3]:
        print(f"  {os.path.basename(path)} → {config.CLASS_NAMES[label]}")
