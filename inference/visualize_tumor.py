"""Visualize pancreatic tumor lesion (`label == 2`) on an abdominal HU-windowed CT slice.

Fixes applied compared to v1:
- Resolved Git merge conflict markers that caused SyntaxError.
- Removed hardcoded personal Windows path.
- Automatically selects the axial slice with peak tumor cross-sectional area instead of `Z // 2`
  (where small pancreatic tumors are often absent), and closes the matplotlib figure cleanly.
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


def save_tumor_visualization(
    image_path: Path,
    mask_path: Path,
    save_path: Path = SCREENSHOTS_DIR / "tumor_detection.png",
    slice_idx: Optional[int] = None,
    tumor_label: int = 2,
) -> Path:
    import matplotlib.pyplot as plt
    import nibabel as nib

    img = nib.load(str(image_path)).get_fdata()
    mask = np.rint(nib.load(str(mask_path)).get_fdata()).astype(np.uint8)

    # Support both MSD multi-class masks (tumor == 2) and binary tumor masks (tumor == 1)
    target_val = tumor_label if np.any(mask == tumor_label) else 1
    if slice_idx is None:
        tumor_areas = np.sum(mask == target_val, axis=(0, 1))
        slice_idx = int(np.argmax(tumor_areas)) if np.any(tumor_areas > 0) else img.shape[2] // 2

    image_slice = window_and_normalize_hu(img[:, :, slice_idx])
    tumor_slice = mask[:, :, slice_idx] == target_val

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(image_slice, cmap="gray")
    ax.imshow(np.ma.masked_where(~tumor_slice, tumor_slice), cmap="hot", alpha=0.55)
    ax.set_title(f"Pancreatic Tumor Detection (Slice z={slice_idx})")
    ax.axis("off")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")
    return save_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render HU-windowed pancreatic tumor overlay.")
    parser.add_argument("--ct", type=Path, default=None, help="Path to CT .nii.gz volume.")
    parser.add_argument("--mask", type=Path, default=None, help="Path to mask .nii.gz.")
    parser.add_argument("--slice-idx", type=int, default=None, help="Optional axial slice index.")
    parser.add_argument("--save-path", type=Path, default=SCREENSHOTS_DIR / "tumor_detection.png")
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

    save_tumor_visualization(ct_path, mask_path, save_path=args.save_path, slice_idx=args.slice_idx)
