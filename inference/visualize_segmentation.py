"""Visualize pancreas parenchyma (`label >= 1`) and tumor (`label == 2`) segmentation on a CT scan.

Fixes applied compared to v1:
- Resolved Git merge conflict markers that caused SyntaxError.
- Removed hardcoded personal Windows path.
- Fixed label bug: plots whole pancreas (`mask > 0`) rather than plotting only tumor (`mask == 2`).
- Applies abdominal HU windowing [-100, 240] and picks the slice with largest organ area.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
    SCREENSHOTS_DIR,
    list_valid_nifti_files,
    window_and_normalize_hu,
)


def save_pancreas_visualization(
    image_path: Path,
    mask_path: Path,
    save_path: Path = SCREENSHOTS_DIR / "segmentation.png",
    slice_idx: Optional[int] = None,
) -> Path:
    import matplotlib.pyplot as plt
    import nibabel as nib

    img = nib.load(str(image_path)).get_fdata()
    mask = np.rint(nib.load(str(mask_path)).get_fdata()).astype(np.uint8)

    if slice_idx is None:
        organ_areas = np.sum(mask > 0, axis=(0, 1))
        slice_idx = int(np.argmax(organ_areas)) if np.any(organ_areas > 0) else img.shape[2] // 2

    image_slice = window_and_normalize_hu(img[:, :, slice_idx])
    pancreas_mask = mask[:, :, slice_idx] > 0
    tumor_mask = mask[:, :, slice_idx] == 2

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(image_slice, cmap="gray")
    ax.imshow(np.ma.masked_where(~pancreas_mask, pancreas_mask), cmap="winter", alpha=0.40)
    if np.any(tumor_mask):
        ax.imshow(np.ma.masked_where(~tumor_mask, tumor_mask), cmap="autumn", alpha=0.60)
    ax.set_title(f"Pancreas & Mass Segmentation (Slice z={slice_idx})")
    ax.axis("off")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render HU-windowed pancreas segmentation overlay.")
    parser.add_argument("--ct", type=Path, default=None, help="Path to CT .nii.gz volume.")
    parser.add_argument("--mask", type=Path, default=None, help="Path to segmentation mask .nii.gz.")
    parser.add_argument("--slice-idx", type=int, default=None, help="Optional axial slice index.")
    parser.add_argument("--save-path", type=Path, default=SCREENSHOTS_DIR / "segmentation.png")
    args = parser.parse_args()

    ct_path = args.ct
    mask_path = args.mask
    if ct_path is None:
        files = list_valid_nifti_files(RAW_IMAGES_DIR)
        if not files:
            raise FileNotFoundError(f"No CT scans found in '{RAW_IMAGES_DIR}'. Pass --ct and --mask.")
        ct_path = RAW_IMAGES_DIR / files[0]
        mask_path = mask_path or (RAW_LABELS_DIR / files[0])

    if mask_path is None:
        raise ValueError("--mask is required when --ct is specified explicitly.")

    save_pancreas_visualization(ct_path, mask_path, save_path=args.save_path, slice_idx=args.slice_idx)
