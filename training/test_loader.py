"""Smoke-test helper for verifying slice dataset shapes and binary target value ranges."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MANIFEST_CSV, PANCREAS_IMAGES_DIR, PANCREAS_MASKS_DIR
from training.dataset import PancreasDataset


def verify_dataset(image_dir: Path, mask_dir: Path, manifest: Path, in_channels: int = 3) -> None:
    ds = PancreasDataset(image_dir=image_dir, mask_dir=mask_dir, manifest_csv=manifest, in_channels=in_channels)
    print(f"Total paired slices discovered: {len(ds)}")
    if len(ds) == 0:
        print("Dataset is empty — run `python data_processing/preprocess_dataset.py` first.")
        return

    img_chw, mask_chw = ds.get_numpy_item(0)
    unique_mask_vals = np.unique(mask_chw)
    print(f"Sample image shape: {img_chw.shape}, range=[{img_chw.min():.3f}, {img_chw.max():.3f}]")
    print(f"Sample mask shape:  {mask_chw.shape}, unique values={unique_mask_vals.tolist()}")
    assert set(unique_mask_vals.tolist()).issubset({0.0, 1.0}), f"Corrupted mask targets: {unique_mask_vals}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify preprocessed segmentation dataset integrity.")
    parser.add_argument("--image-dir", type=Path, default=PANCREAS_IMAGES_DIR)
    parser.add_argument("--mask-dir", type=Path, default=PANCREAS_MASKS_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--in-channels", type=int, choices=[1, 3], default=3)
    args = parser.parse_args()
    verify_dataset(args.image_dir, args.mask_dir, args.manifest, args.in_channels)
